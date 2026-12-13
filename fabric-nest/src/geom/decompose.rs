use crate::geom::distance::point_in_polygon;
use crate::geom::{clean_collinear, polygon_signed_area, Vec2};

#[inline]
fn point_in_triangle_strict(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c1 = (b - a).cross(p - a);
    let c2 = (c - b).cross(p - b);
    let c3 = (a - c).cross(p - c);
    c1 > -1e-10 && c2 > -1e-10 && c3 > -1e-10
}

/// Robust Ear-Clipping triangulation on an internal collinear-cleaned copy (3..=256+ vertices).
/// Never mutates original vertices used for JSON output.
pub fn triangulate_polygon(pts: &[Vec2]) -> Vec<[Vec2; 3]> {
    let mut clean = clean_collinear(pts, 1e-8);
    if clean.len() < 3 {
        if pts.len() >= 3 {
            return vec![[pts[0], pts[1], pts[2]]];
        }
        return Vec::new();
    }
    if polygon_signed_area(&clean) < 0.0 {
        clean.reverse();
    }

    let mut idx: Vec<usize> = (0..clean.len()).collect();
    let mut tris = Vec::with_capacity(clean.len().saturating_sub(2));
    let mut guard = clean.len() * clean.len() + 16;

    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx.len();
        let mut ear_pos: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;

        for i in 0..m {
            let ia = idx[(i + m - 1) % m];
            let ib = idx[i];
            let ic = idx[(i + 1) % m];
            let a = clean[ia];
            let b = clean[ib];
            let c = clean[ic];

            let cross = (b - a).cross(c - a);
            if cross <= 1e-11 {
                continue;
            }
            let mut empty = true;
            for &ik in &idx {
                if ik == ia || ik == ib || ik == ic {
                    continue;
                }
                let p = clean[ik];
                if p.dist_sq(a) <= 1e-18 || p.dist_sq(b) <= 1e-18 || p.dist_sq(c) <= 1e-18 {
                    continue;
                }
                if point_in_triangle_strict(p, a, b, c) {
                    empty = false;
                    break;
                }
            }
            if empty {
                // Prefer well-shaped ears (high area / perimeter^2)
                let perim_sq = a.dist_sq(b) + b.dist_sq(c) + c.dist_sq(a);
                let score = cross / (perim_sq + 1e-12);
                if score > best_score {
                    best_score = score;
                    ear_pos = Some(i);
                }
            }
        }

        if let Some(pos) = ear_pos {
            let ia = idx[(pos + m - 1) % m];
            let ib = idx[pos];
            let ic = idx[(pos + 1) % m];
            tris.push([clean[ia], clean[ib], clean[ic]]);
            idx.remove(pos);
        } else {
            // Numerical degeneracy fallback: clip convex corner whose centroid is inside polygon
            let mut fallback_pos = None;
            for i in 0..m {
                let ia = idx[(i + m - 1) % m];
                let ib = idx[i];
                let ic = idx[(i + 1) % m];
                let a = clean[ia];
                let b = clean[ib];
                let c = clean[ic];
                if (b - a).cross(c - a) >= -1e-9 {
                    let mid = (a + b + c) * (1.0 / 3.0);
                    if point_in_polygon(mid, &clean) {
                        fallback_pos = Some(i);
                        break;
                    }
                }
            }
            let pos = fallback_pos.unwrap_or(0);
            let ia = idx[(pos + m - 1) % m];
            let ib = idx[pos];
            let ic = idx[(pos + 1) % m];
            if (clean[ib] - clean[ia]).cross(clean[ic] - clean[ia]) > 1e-12 {
                tris.push([clean[ia], clean[ib], clean[ic]]);
            }
            idx.remove(pos);
        }
    }

    if idx.len() == 3 {
        let a = clean[idx[0]];
        let b = clean[idx[1]];
        let c = clean[idx[2]];
        if (b - a).cross(c - a).abs() > 1e-12 {
            tris.push([a, b, c]);
        }
    }
    tris
}

/// Exact Separating Axis Theorem (SAT) minimum translation penetration depth between two CCW triangles.
/// Returns 0.0 when disjoint or merely touching, > 0.0 when interiors overlap.
/// Zero allocations; used in Stage 2 `loss.rs` so sharp corners outside Poles never have flat gradient.
#[inline]
pub fn triangles_penetration_depth(t1: &[Vec2; 3], t2: &[Vec2; 3]) -> f64 {
    let mut min_overlap = f64::INFINITY;

    for tri in [t1, t2] {
        for i in 0..3 {
            let e = tri[(i + 1) % 3] - tri[i];
            let len = e.norm();
            if len <= 1e-12 {
                continue;
            }
            // Outward unit normal for CCW triangle
            let axis = Vec2::new(e.y / len, -e.x / len);

            let mut min1 = f64::INFINITY;
            let mut max1 = f64::NEG_INFINITY;
            let mut min2 = f64::INFINITY;
            let mut max2 = f64::NEG_INFINITY;
            for k in 0..3 {
                let p1 = t1[k].dot(axis);
                let p2 = t2[k].dot(axis);
                if p1 < min1 { min1 = p1; }
                if p1 > max1 { max1 = p1; }
                if p2 < min2 { min2 = p2; }
                if p2 > max2 { max2 = p2; }
            }
            let overlap = max1.min(max2) - min1.max(min2);
            if overlap <= 0.0 {
                return 0.0;
            }
            if overlap < min_overlap {
                min_overlap = overlap;
            }
        }
    }

    if min_overlap.is_finite() {
        min_overlap
    } else {
        0.0
    }
}

/// Visvalingam-Whyatt area-based polygon decimation to at most `max_verts` vertices
/// for coarse multi-resolution SAT overlap estimation during Stage 2 coarse separation.
pub fn simplify_polygon_vw(pts: &[Vec2], max_verts: usize) -> Vec<Vec2> {
    let target = max_verts.max(3);
    if pts.len() <= target {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    while cur.len() > target {
        let m = cur.len();
        let mut best_idx = 0usize;
        let mut best_area = f64::INFINITY;
        for i in 0..m {
            let prev = cur[(i + m - 1) % m];
            let p = cur[i];
            let next = cur[(i + 1) % m];
            let area2 = (p - prev).cross(next - prev).abs();
            if area2 < best_area {
                best_area = area2;
                best_idx = i;
            }
        }
        cur.remove(best_idx);
    }
    let orig_area = polygon_signed_area(pts).abs();
    let new_area = polygon_signed_area(&cur).abs();
    if new_area > 1e-6 && (orig_area <= 1e-6 || (new_area >= 0.80 * orig_area && new_area <= 1.20 * orig_area)) {
        cur
    } else {
        pts.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::polygon_area;
    use crate::io::read_problem;
    use crate::model::Shape;
    use std::fs;
    use std::path::PathBuf;

    fn check_dir_triangulation(dir: PathBuf) {
        if !dir.exists() {
            return;
        }
        for entry in fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let prob = read_problem(&p).unwrap();
            for spec in &prob.pieces {
                if let Shape::Polygon { vertices } = &spec.shape {
                    let expected = polygon_area(vertices);
                    let tris = triangulate_polygon(vertices);
                    let got: f64 = tris
                        .iter()
                        .map(|t| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).abs())
                        .sum();
                    assert!(
                        (got - expected).abs() < 1e-3,
                        "{} piece {}: tri area {:.6} != shoelace {:.6}",
                        p.display(),
                        spec.id,
                        got,
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn triangulates_all_train_and_stress_tests_accurately() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        check_dir_triangulation(root.join("train"));
        check_dir_triangulation(root.join("stress_tests"));
    }

    #[test]
    fn sat_penetration_is_monotonic_for_overlapping_tips() {
        let t1 = [Vec2::new(0.0, 0.0), Vec2::new(20.0, 5.0), Vec2::new(0.0, 10.0)];
        let mk_t2 = |dx: f64| {
            [
                Vec2::new(dx, 5.0),
                Vec2::new(dx + 20.0, 0.0),
                Vec2::new(dx + 20.0, 10.0),
            ]
        };
        assert_eq!(triangles_penetration_depth(&t1, &mk_t2(21.0)), 0.0);
        let d_shallow = triangles_penetration_depth(&t1, &mk_t2(18.0));
        let d_deep = triangles_penetration_depth(&t1, &mk_t2(12.0));
        assert!(d_shallow > 0.0);
        assert!(d_deep > d_shallow);
    }
}
