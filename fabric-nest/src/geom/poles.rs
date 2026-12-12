use crate::geom::distance::{point_in_polygon, point_to_polygon_boundary_dist};
use crate::geom::{Aabb, RigidTransform, Vec2};
use crate::model::Shape;

/// Structure-of-Arrays (SoA) layout of Medial-Axis Poles (maximal inscribed circles)
/// for SIMD-friendly O(1) fail-fast collision rejection and smooth penetration depth.
#[derive(Clone, Debug, Default)]
pub struct PolesSoa {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub rs: Vec<f64>,
}

impl PolesSoa {
    #[inline]
    pub fn len(&self) -> usize {
        self.rs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rs.is_empty()
    }

    /// Transforms local poles into world coordinates without allocating.
    #[inline]
    pub fn transform_into(&self, tf: RigidTransform, out: &mut PolesSoa) {
        let n = self.rs.len();
        out.xs.resize(n, 0.0);
        out.ys.resize(n, 0.0);
        out.rs.resize(n, 0.0);
        for i in 0..n {
            let lx = self.xs[i];
            let ly = self.ys[i];
            out.xs[i] = tf.tx + (tf.cos * lx - tf.sin * ly);
            out.ys[i] = tf.ty + (tf.sin * lx + tf.cos * ly);
            out.rs[i] = self.rs[i];
        }
    }

    /// Fail-fast reject: returns true if ANY pole pair has distance < `min_gap`.
    /// Since every pole lies 100% inside its parent shape, pole violation => guaranteed shape violation!
    #[inline]
    pub fn violates_gap(&self, other: &PolesSoa, min_gap: f64) -> bool {
        let na = self.rs.len();
        let nb = other.rs.len();
        for i in 0..na {
            let ax = self.xs[i];
            let ay = self.ys[i];
            let ar = self.rs[i] + min_gap;
            for j in 0..nb {
                let dx = ax - other.xs[j];
                let dy = ay - other.ys[j];
                let thresh = ar + other.rs[j];
                if dx * dx + dy * dy < thresh * thresh {
                    return true;
                }
            }
        }
        false
    }

    /// Smooth penetration depth across all overlapping pole pairs (including `min_gap`).
    #[inline]
    pub fn penetration_sum(&self, other: &PolesSoa, min_gap: f64) -> f64 {
        let na = self.rs.len();
        let nb = other.rs.len();
        let mut sum = 0.0;
        for i in 0..na {
            let ax = self.xs[i];
            let ay = self.ys[i];
            let ar = self.rs[i] + min_gap;
            for j in 0..nb {
                let dx = ax - other.xs[j];
                let dy = ay - other.ys[j];
                let thresh = ar + other.rs[j];
                let d2 = dx * dx + dy * dy;
                if d2 < thresh * thresh {
                    sum += thresh - d2.sqrt();
                }
            }
        }
        sum
    }
}

#[inline]
fn signed_clearance(p: Vec2, poly: &[Vec2]) -> f64 {
    let d = point_to_polygon_boundary_dist(p, poly);
    if point_in_polygon(p, poly) {
        d
    } else {
        -d
    }
}

/// Computes `max_poles` (e.g. 8..12) diverse maximal inscribed circles (Polylabel multi-pole)
/// sorted by radius descending. Every returned pole is strictly inside `shape` with exact safe radius.
pub fn compute_poles(shape: &Shape, max_poles: usize) -> PolesSoa {
    match shape {
        Shape::Circle { radius } => PolesSoa {
            xs: vec![0.0],
            ys: vec![0.0],
            rs: vec![*radius],
        },
        Shape::Polygon { vertices } => {
            let target_k = max_poles.clamp(1, 16);
            let aabb = Aabb::from_points(vertices);
            let w = aabb.width();
            let h = aabb.height();
            if w <= 1e-9 || h <= 1e-9 {
                return PolesSoa::default();
            }

            // Build candidate interior grid (22 x 22 -> up to 484 interior samples)
            let gx = 22usize;
            let gy = 22usize;
            let mut candidates: Vec<(Vec2, f64)> = Vec::with_capacity(gx * gy);
            for iy in 0..gy {
                let y = aabb.min_y + h * ((iy as f64 + 0.5) / (gy as f64));
                for ix in 0..gx {
                    let x = aabb.min_x + w * ((ix as f64 + 0.5) / (gx as f64));
                    let p = Vec2::new(x, y);
                    if point_in_polygon(p, vertices) {
                        let r = point_to_polygon_boundary_dist(p, vertices);
                        if r > 1e-4 {
                            candidates.push((p, r));
                        }
                    }
                }
            }

            // Fallback: include triangle centroids if polygon is needle-thin and missed uniform grid
            if candidates.len() < target_k {
                for tri in crate::geom::decompose::triangulate_polygon(vertices) {
                    let c = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
                    if point_in_polygon(c, vertices) {
                        let r = point_to_polygon_boundary_dist(c, vertices);
                        if r > 1e-4 {
                            candidates.push((c, r));
                        }
                    }
                }
            }

            let mut chosen: Vec<(Vec2, f64)> = Vec::with_capacity(target_k);
            let step_init = (w.min(h) * 0.08).max(0.5);

            for _ in 0..target_k {
                // Pick candidate maximizing uncovered clearance:
                // score(p) = min(boundary_dist(p), min_{prev} (dist(p, prev.c) - 0.65 * prev.r))
                let mut best_seed: Option<(Vec2, f64)> = None;
                for &(p, r_bound) in &candidates {
                    let mut eff = r_bound;
                    for &(pc, pr) in &chosen {
                        let uncovered = p.dist(pc) - 0.65 * pr;
                        if uncovered < eff {
                            eff = uncovered;
                        }
                    }
                    if eff > 0.15 && best_seed.map_or(true, |(_, bs)| eff > bs) {
                        best_seed = Some((p, eff));
                    }
                }

                let Some((mut center, _)) = best_seed else {
                    break;
                };

                // Multi-scale pattern hill-climb on uncovered clearance (keeping point strictly inside)
                let mut step = step_init;
                while step >= 0.05 {
                    let cur_score = uncovered_score(center, vertices, &chosen);
                    let mut improved = false;
                    for (dx, dy) in [
                        (step, 0.0),
                        (-step, 0.0),
                        (0.0, step),
                        (0.0, -step),
                        (step * 0.707, step * 0.707),
                        (-step * 0.707, step * 0.707),
                        (step * 0.707, -step * 0.707),
                        (-step * 0.707, -step * 0.707),
                    ] {
                        let cand = Vec2::new(center.x + dx, center.y + dy);
                        let sc = uncovered_score(cand, vertices, &chosen);
                        if sc > cur_score + 1e-6 {
                            center = cand;
                            improved = true;
                            break;
                        }
                    }
                    if !improved {
                        step *= 0.5;
                    }
                }

                if point_in_polygon(center, vertices) {
                    let exact_r = point_to_polygon_boundary_dist(center, vertices);
                    if exact_r > 0.1 {
                        chosen.push((center, exact_r));
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            chosen.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let mut soa = PolesSoa {
                xs: Vec::with_capacity(chosen.len()),
                ys: Vec::with_capacity(chosen.len()),
                rs: Vec::with_capacity(chosen.len()),
            };
            for (c, r) in chosen {
                soa.xs.push(c.x);
                soa.ys.push(c.y);
                soa.rs.push(r);
            }
            soa
        }
    }
}

#[inline]
fn uncovered_score(p: Vec2, poly: &[Vec2], chosen: &[(Vec2, f64)]) -> f64 {
    let cl = signed_clearance(p, poly);
    if cl <= 0.0 {
        return cl;
    }
    let mut eff = cl;
    for &(pc, pr) in chosen {
        let u = p.dist(pc) - 0.65 * pr;
        if u < eff {
            eff = u;
        }
    }
    eff
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_problem;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn all_poles_lie_strictly_inside_polygons_with_valid_radii() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        // Verify on all 52 stress_tests + sample 50 train files (fast in debug, 100% invariant coverage)
        for (dir_name, limit) in [("stress_tests", 100usize), ("train", 50usize)] {
            let dir = root.join(dir_name);
            if !dir.exists() {
                continue;
            }
            for entry in fs::read_dir(dir).unwrap().flatten().take(limit) {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                let prob = read_problem(&p).unwrap();
                for spec in &prob.pieces {
                    let poles = compute_poles(&spec.shape, 8);
                    assert!(!poles.is_empty(), "{} {} produced 0 poles", p.display(), spec.id);
                    if let Shape::Polygon { vertices } = &spec.shape {
                        for i in 0..poles.len() {
                            let c = Vec2::new(poles.xs[i], poles.ys[i]);
                            let r = poles.rs[i];
                            assert!(point_in_polygon(c, vertices));
                            let bound_d = point_to_polygon_boundary_dist(c, vertices);
                            assert!(
                                r <= bound_d + 1e-9,
                                "pole radius {r} > boundary dist {bound_d}"
                            );
                        }
                    }
                }
            }
        }
    }
}
