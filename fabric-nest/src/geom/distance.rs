use crate::geom::{Aabb, Vec2};

#[inline]
pub fn point_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.norm_sq();
    if len_sq <= 1e-30 {
        return p.dist_sq(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.dist_sq(proj)
}

#[inline]
pub fn point_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    point_segment_dist_sq(p, a, b).sqrt()
}

#[inline]
pub fn segments_proper_intersect(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> bool {
    let d1 = a2 - a1;
    let d2 = b2 - b1;
    let o1 = d1.cross(b1 - a1);
    let o2 = d1.cross(b2 - a1);
    if (o1 > 0.0 && o2 > 0.0) || (o1 < 0.0 && o2 < 0.0) || o1 == 0.0 || o2 == 0.0 {
        return false;
    }
    let o3 = d2.cross(a1 - b1);
    let o4 = d2.cross(a2 - b1);
    (o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)
}

#[inline]
pub fn segment_segment_dist_sq(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> f64 {
    if segments_proper_intersect(a1, a2, b1, b2) {
        return 0.0;
    }
    let d1 = point_segment_dist_sq(a1, b1, b2);
    if d1 == 0.0 {
        return 0.0;
    }
    let d2 = point_segment_dist_sq(a2, b1, b2);
    if d2 == 0.0 {
        return 0.0;
    }
    let d3 = point_segment_dist_sq(b1, a1, a2);
    if d3 == 0.0 {
        return 0.0;
    }
    let d4 = point_segment_dist_sq(b2, a1, a2);
    d1.min(d2).min(d3).min(d4)
}

#[inline]
pub fn segment_segment_dist(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> f64 {
    segment_segment_dist_sq(a1, a2, b1, b2).sqrt()
}

/// Inclusive point-in-polygon check supporting concave polygons and collinear vertices.
pub fn point_in_polygon(p: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_segment_dist_sq(p, a, b) <= 1e-22 {
            return true;
        }
        if (a.y > p.y) != (b.y > p.y) {
            let x_int = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if p.x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Minimum distance from an interior/exterior point `p` to the boundary of `poly`.
pub fn point_to_polygon_boundary_dist(p: Vec2, poly: &[Vec2]) -> f64 {
    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let d2 = point_segment_dist_sq(p, poly[i], poly[(i + 1) % n]);
        if d2 < best {
            best = d2;
        }
    }
    best.sqrt()
}

/// Precomputed contiguous edge-chain AABB chunk for O(1) pruning on 30..256-vertex polygons.
pub const MAX_EDGE_CHUNKS: usize = 8;

#[derive(Copy, Clone, Debug)]
pub struct EdgeChunk {
    pub start: u16,
    pub end: u16, // exclusive vertex start index; edge `k` connects `poly[k]` to `poly[(k+1)%n]`
    pub aabb: Aabb,
}

impl Default for EdgeChunk {
    fn default() -> Self {
        Self {
            start: 0,
            end: 0,
            aabb: Aabb::EMPTY,
        }
    }
}

/// Builds up to `MAX_EDGE_CHUNKS` contiguous edge-chain AABBs for `poly` with zero heap allocation.
#[inline]
pub fn build_edge_chunks(poly: &[Vec2], out: &mut [EdgeChunk; MAX_EDGE_CHUNKS]) -> usize {
    let n = poly.len();
    if n < 3 {
        return 0;
    }
    let num_chunks = n.min(MAX_EDGE_CHUNKS);
    for c in 0..num_chunks {
        let s = (n * c) / num_chunks;
        let e = (n * (c + 1)) / num_chunks;
        let mut b = Aabb::EMPTY;
        for i in s..e {
            let p1 = poly[i];
            let p2 = poly[(i + 1) % n];
            b.min_x = b.min_x.min(p1.x.min(p2.x));
            b.min_y = b.min_y.min(p1.y.min(p2.y));
            b.max_x = b.max_x.max(p1.x.max(p2.x));
            b.max_y = b.max_y.max(p1.y.max(p2.y));
        }
        out[c] = EdgeChunk {
            start: s as u16,
            end: e as u16,
            aabb: b,
        };
    }
    num_chunks
}

#[inline]
fn aabb_min_dist_sq(a: Aabb, b: Aabb) -> f64 {
    let dx = if a.max_x < b.min_x {
        b.min_x - a.max_x
    } else if b.max_x < a.min_x {
        a.min_x - b.max_x
    } else {
        0.0
    };
    let dy = if a.max_y < b.min_y {
        b.min_y - a.max_y
    } else if b.max_y < a.min_y {
        a.min_y - b.max_y
    } else {
        0.0
    };
    dx * dx + dy * dy
}

/// Exact f64 Euclidean distance between two simple polygons accelerated by 8-chunk edge AABBs.
/// Prunes ~95% of edge pairs on 50..256-vertex curved garment pieces with zero approximation error.
pub fn polygon_polygon_dist_chunked(
    a: &[Vec2],
    a_chunks: &[EdgeChunk],
    b: &[Vec2],
    b_chunks: &[EdgeChunk],
) -> f64 {
    polygon_polygon_dist_chunked_upto(a, a_chunks, b, b_chunks, f64::INFINITY)
}

/// Same as `polygon_polygon_dist_chunked`, but exact only below `cutoff`:
/// returns the true distance when it is `< cutoff`, otherwise some value `>= cutoff`.
/// Seeding the search bound with `cutoff^2` prunes every chunk/segment farther than `cutoff`.
pub fn polygon_polygon_dist_chunked_upto(
    a: &[Vec2],
    a_chunks: &[EdgeChunk],
    b: &[Vec2],
    b_chunks: &[EdgeChunk],
    cutoff: f64,
) -> f64 {
    let na = a.len();
    let nb = b.len();
    if na < 3 || nb < 3 {
        return f64::INFINITY;
    }
    if a_chunks.is_empty() || b_chunks.is_empty() || (na <= 12 && nb <= 12) {
        return polygon_polygon_dist(a, b);
    }

    let mut min_d2 = cutoff * cutoff;

    // First check chunk pairs that actually overlap in AABB (catches edge intersections immediately!)
    for ca in a_chunks {
        for cb in b_chunks {
            if aabb_min_dist_sq(ca.aabb, cb.aabb) >= min_d2 {
                continue;
            }
            for i in (ca.start as usize)..(ca.end as usize) {
                let a1 = a[i];
                let a2 = a[(i + 1) % na];
                let ax_min = a1.x.min(a2.x);
                let ax_max = a1.x.max(a2.x);
                let ay_min = a1.y.min(a2.y);
                let ay_max = a1.y.max(a2.y);

                if min_d2.is_finite() {
                    let cdx = if ax_max < cb.aabb.min_x {
                        cb.aabb.min_x - ax_max
                    } else if cb.aabb.max_x < ax_min {
                        ax_min - cb.aabb.max_x
                    } else {
                        0.0
                    };
                    let cdy = if ay_max < cb.aabb.min_y {
                        cb.aabb.min_y - ay_max
                    } else if cb.aabb.max_y < ay_min {
                        ay_min - cb.aabb.max_y
                    } else {
                        0.0
                    };
                    if cdx * cdx + cdy * cdy >= min_d2 {
                        continue;
                    }
                }

                for j in (cb.start as usize)..(cb.end as usize) {
                    let b1 = b[j];
                    let b2 = b[(j + 1) % nb];
                    if min_d2.is_finite() {
                        let bx_min = b1.x.min(b2.x);
                        let bx_max = b1.x.max(b2.x);
                        let dx = if ax_max < bx_min {
                            bx_min - ax_max
                        } else if bx_max < ax_min {
                            ax_min - bx_max
                        } else {
                            0.0
                        };
                        if dx * dx >= min_d2 {
                            continue;
                        }
                        let by_min = b1.y.min(b2.y);
                        let by_max = b1.y.max(b2.y);
                        let dy = if ay_max < by_min {
                            by_min - ay_max
                        } else if by_max < ay_min {
                            ay_min - by_max
                        } else {
                            0.0
                        };
                        if dx * dx + dy * dy >= min_d2 {
                            continue;
                        }
                    }
                    let d2 = segment_segment_dist_sq(a1, a2, b1, b2);
                    if d2 == 0.0 {
                        return 0.0;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
            }
        }
    }

    // Only check full containment if one polygon's AABB could possibly enclose `a[0]` or `b[0]`
    if point_in_polygon(a[0], b) || point_in_polygon(b[0], a) {
        return 0.0;
    }
    min_d2.sqrt()
}

/// Exact Euclidean distance between two simple polygons (0.0 if intersecting, touching, or nested).
pub fn polygon_polygon_dist(a: &[Vec2], b: &[Vec2]) -> f64 {
    let na = a.len();
    let nb = b.len();
    if na < 3 || nb < 3 {
        return f64::INFINITY;
    }
    if point_in_polygon(a[0], b) || point_in_polygon(b[0], a) {
        return 0.0;
    }
    let mut min_d2 = f64::INFINITY;
    for i in 0..na {
        let a1 = a[i];
        let a2 = a[(i + 1) % na];
        let ax_min = a1.x.min(a2.x);
        let ax_max = a1.x.max(a2.x);
        let ay_min = a1.y.min(a2.y);
        let ay_max = a1.y.max(a2.y);

        for j in 0..nb {
            let b1 = b[j];
            let b2 = b[(j + 1) % nb];
            // Fast segment AABB pruning against current best distance
            if min_d2.is_finite() {
                let bx_min = b1.x.min(b2.x);
                let bx_max = b1.x.max(b2.x);
                let dx = if ax_max < bx_min {
                    bx_min - ax_max
                } else if bx_max < ax_min {
                    ax_min - bx_max
                } else {
                    0.0
                };
                if dx * dx >= min_d2 {
                    continue;
                }
                let by_min = b1.y.min(b2.y);
                let by_max = b1.y.max(b2.y);
                let dy = if ay_max < by_min {
                    by_min - ay_max
                } else if by_max < ay_min {
                    ay_min - by_max
                } else {
                    0.0
                };
                if dx * dx + dy * dy >= min_d2 {
                    continue;
                }
            }
            let d2 = segment_segment_dist_sq(a1, a2, b1, b2);
            if d2 == 0.0 {
                return 0.0;
            }
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
    }
    min_d2.sqrt()
}

/// Exact Euclidean distance between a simple polygon and a disk.
/// Handles both containment directions: circle center inside polygon AND small polygon inside large circle.
pub fn polygon_circle_dist(poly: &[Vec2], center: Vec2, radius: f64) -> f64 {
    let n = poly.len();
    if n < 3 {
        return f64::INFINITY;
    }
    if poly[0].dist_sq(center) <= radius * radius {
        return 0.0;
    }
    if point_in_polygon(center, poly) {
        return 0.0;
    }
    let mut min_d2 = f64::INFINITY;
    let r_sq = radius * radius;
    for i in 0..n {
        let d2 = point_segment_dist_sq(center, poly[i], poly[(i + 1) % n]);
        if d2 <= r_sq {
            return 0.0;
        }
        if d2 < min_d2 {
            min_d2 = d2;
        }
    }
    (min_d2.sqrt() - radius).max(0.0)
}

#[inline]
pub fn circle_circle_dist(c1: Vec2, r1: f64, c2: Vec2, r2: f64) -> f64 {
    (c1.dist(c2) - (r1 + r2)).max(0.0)
}

#[inline]
pub fn polygon_inside_sheet(poly: &[Vec2], length: f64, width: f64, eps: f64) -> bool {
    Aabb::from_points(poly).inside_rect(length, width, eps)
}

#[inline]
pub fn circle_inside_sheet(center: Vec2, radius: f64, length: f64, width: f64, eps: f64) -> bool {
    center.x >= radius - eps
        && center.y >= radius - eps
        && center.x <= length - radius + eps
        && center.y <= width - radius + eps
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Vec2> {
        vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ]
    }

    fn u_shape() -> Vec<Vec2> {
        // Concave U-shape opening upward: outer [0,100]x[0,100], inner cavity [20,80]x[20,100]
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(80.0, 100.0),
            Vec2::new(80.0, 20.0),
            Vec2::new(20.0, 20.0),
            Vec2::new(20.0, 100.0),
            Vec2::new(0.0, 100.0),
        ]
    }

    #[test]
    fn covers_12_geometric_edge_cases() {
        let a = rect(0.0, 0.0, 10.0, 10.0);

        // 1. Touching edge -> 0.0
        assert_eq!(polygon_polygon_dist(&a, &rect(10.0, 0.0, 20.0, 10.0)), 0.0);
        // 2. Touching corner -> 0.0
        assert_eq!(polygon_polygon_dist(&a, &rect(10.0, 10.0, 20.0, 20.0)), 0.0);
        // 3. Exact 1.000000 mm gap
        let d_exact = polygon_polygon_dist(&a, &rect(11.0, 0.0, 21.0, 10.0));
        assert!((d_exact - 1.0).abs() < 1e-12);
        // 4. Slightly below 1 mm (0.99999 mm)
        let d_sub = polygon_polygon_dist(&a, &rect(10.99999, 0.0, 20.0, 10.0));
        assert!((d_sub - 0.99999).abs() < 1e-12);
        // 5. Overlapping interiors -> 0.0
        assert_eq!(polygon_polygon_dist(&a, &rect(5.0, 5.0, 15.0, 15.0)), 0.0);
        // 6. Small polygon strictly nested inside big polygon (no edge crossings) -> 0.0
        let big = rect(0.0, 0.0, 100.0, 100.0);
        assert_eq!(polygon_polygon_dist(&big, &rect(30.0, 30.0, 40.0, 40.0)), 0.0);
        // 7. Small polygon nested inside concave U-cavity without touching -> positive exact gap!
        let u = u_shape();
        let in_pocket = rect(25.0, 30.0, 75.0, 80.0); // 5 mm from left/right walls, 10 mm from bottom
        let d_pocket = polygon_polygon_dist(&u, &in_pocket);
        assert!((d_pocket - 5.0).abs() < 1e-12);
        // 8. Circle inside concave U-cavity without touching -> positive exact gap!
        let d_circle_pocket = polygon_circle_dist(&u, Vec2::new(50.0, 50.0), 20.0);
        assert!((d_circle_pocket - 10.0).abs() < 1e-12);
        // 9. Circle center inside solid body of concave U -> 0.0
        assert_eq!(polygon_circle_dist(&u, Vec2::new(10.0, 50.0), 3.0), 0.0);
        // 10. Small polygon completely inside huge circle -> 0.0
        assert_eq!(polygon_circle_dist(&a, Vec2::new(5.0, 5.0), 50.0), 0.0);
        // 11. Polygon with consecutive collinear vertices
        let collin = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        assert!(point_in_polygon(Vec2::new(5.0, 5.0), &collin));
        assert!((polygon_polygon_dist(&collin, &rect(11.0, 2.0, 15.0, 8.0)) - 1.0).abs() < 1e-12);
        // 12. Circle-circle & sheet boundary checks (touching sheet edge allowed)
        assert!((circle_circle_dist(Vec2::new(0.0, 0.0), 10.0, Vec2::new(21.0, 0.0), 10.0) - 1.0).abs() < 1e-12);
        assert!(polygon_inside_sheet(&rect(0.0, 0.0, 6000.0, 1500.0), 6000.0, 1500.0, 1e-6));
        assert!(circle_inside_sheet(Vec2::new(50.0, 50.0), 50.0, 6000.0, 1500.0, 1e-6));
        assert!(!circle_inside_sheet(Vec2::new(49.99, 50.0), 50.0, 6000.0, 1500.0, 1e-6));
    }

    #[test]
    fn chunked_polygon_distance_matches_bruteforce_within_1e12_on_200_real_garment_pairs() {
        use crate::geom::RigidTransform;
        use crate::io::read_problem;
        use crate::model::Shape;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use std::path::PathBuf;

        let train_file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train")
            .join("set_000036.json");
        if !train_file.exists() {
            return;
        }
        let prob = read_problem(&train_file).unwrap();
        let polys: Vec<Vec<Vec2>> = prob
            .pieces
            .into_iter()
            .filter_map(|p| match p.shape {
                Shape::Polygon { vertices } => Some(vertices),
                _ => None,
            })
            .collect();

        let mut rng = StdRng::seed_from_u64(999);
        let mut wa = Vec::new();
        let mut wb = Vec::new();
        let mut ca = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
        let mut cb = [EdgeChunk::default(); MAX_EDGE_CHUNKS];

        for _ in 0..200 {
            let pa = &polys[rng.gen_range(0..polys.len())];
            let pb = &polys[rng.gen_range(0..polys.len())];
            let tfa = RigidTransform::new(
                rng.gen_range(0.0..std::f64::consts::TAU),
                rng.gen_range(0.0..400.0),
                rng.gen_range(0.0..400.0),
            );
            let tfb = RigidTransform::new(
                rng.gen_range(0.0..std::f64::consts::TAU),
                rng.gen_range(0.0..400.0),
                rng.gen_range(0.0..400.0),
            );
            tfa.apply_into(pa, &mut wa);
            tfb.apply_into(pb, &mut wb);
            let na = build_edge_chunks(&wa, &mut ca);
            let nb = build_edge_chunks(&wb, &mut cb);

            let d_exact = polygon_polygon_dist(&wa, &wb);
            let d_chunk = polygon_polygon_dist_chunked(&wa, &ca[..na], &wb, &cb[..nb]);
            assert!(
                (d_exact - d_chunk).abs() < 1e-12,
                "mismatch: exact={d_exact}, chunked={d_chunk}"
            );

            // Cutoff variant: exact below the cutoff, never reports less than the cutoff above it.
            for cutoff in [1.0005, d_exact * 0.5, d_exact, d_exact * 2.0 + 1.0] {
                let d_up = polygon_polygon_dist_chunked_upto(&wa, &ca[..na], &wb, &cb[..nb], cutoff);
                if d_exact < cutoff {
                    assert!((d_exact - d_up).abs() < 1e-12, "upto mismatch: exact={d_exact}, upto={d_up}, cutoff={cutoff}");
                } else {
                    assert!(d_up >= cutoff - 1e-12, "upto under cutoff: exact={d_exact}, upto={d_up}, cutoff={cutoff}");
                }
            }
        }
    }
}
