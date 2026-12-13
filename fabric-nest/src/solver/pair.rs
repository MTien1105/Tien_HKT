use crate::geom::distance::{
    build_edge_chunks, circle_circle_dist, point_in_polygon, point_to_polygon_boundary_dist,
    polygon_circle_dist, polygon_polygon_dist_chunked_upto, EdgeChunk, MAX_EDGE_CHUNKS,
};
use crate::geom::offset::convex_hull;
use crate::geom::{polygon_area, Aabb, RigidTransform, Vec2};
use crate::model::Shape;
use std::time::Instant;

#[inline]
fn poly_pair_clear(a: &[Vec2], ca: &[EdgeChunk], b: &[Vec2], safe_gap: f64) -> bool {
    let mut cb = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
    let nb = build_edge_chunks(b, &mut cb);
    polygon_polygon_dist_chunked_upto(a, ca, b, &cb[..nb], safe_gap) >= safe_gap
}

/// Computes candidate orientations (in radians, within [0, 2*pi)) for a shape:
/// - Circle: [0.0] (rotationally invariant)
/// - Polygon: exact golden-section diagonal fit angle (when piece span approaches sheet length),
///   hull-edge horizontal & vertical alignments, sheet-diagonal alignments, plus `uniform_count` even angles.
pub fn compute_candidate_angles(
    shape: &Shape,
    sheet_l: f64,
    sheet_w: f64,
    uniform_count: usize,
) -> Vec<f64> {
    match shape {
        Shape::Circle { .. } => vec![0.0],
        Shape::Polygon { vertices } => {
            let mut raw = Vec::with_capacity(uniform_count + 32);
            let two_pi = std::f64::consts::TAU;
            let norm_ang = |a: f64| -> f64 { a.rem_euclid(two_pi) };

            let hull = convex_hull(vertices);
            let b0 = if hull.is_empty() {
                Aabb::EMPTY
            } else {
                Aabb::from_points(&hull)
            };

            // 0. Exact golden-section diagonal-fit angle for long pieces (e.g. 6175 x 10 in 6000 x 1500)
            if hull.len() >= 2
                && b0.width().hypot(b0.height()) > sheet_l * 0.90 {
                    let excess = |theta: f64| -> f64 {
                        let (s, c) = theta.sin_cos();
                        let mut min_x = f64::INFINITY;
                        let mut max_x = f64::NEG_INFINITY;
                        let mut min_y = f64::INFINITY;
                        let mut max_y = f64::NEG_INFINITY;
                        for &p in &hull {
                            let rx = c * p.x - s * p.y;
                            let ry = s * p.x + c * p.y;
                            min_x = min_x.min(rx);
                            max_x = max_x.max(rx);
                            min_y = min_y.min(ry);
                            max_y = max_y.max(ry);
                        }
                        ((max_x - min_x) - sheet_l).max((max_y - min_y) - sheet_w)
                    };
                    let steps = 360usize;
                    let dt = std::f64::consts::PI / (steps as f64);
                    let mut best_ang = 0.0_f64;
                    let mut best_exc = f64::INFINITY;
                    for s in 0..steps {
                        let ang = dt * (s as f64);
                        let exc = excess(ang);
                        if exc < best_exc {
                            best_exc = exc;
                            best_ang = ang;
                        }
                    }
                    let inv_phi = 0.618_033_988_749_894_9_f64;
                    let mut a = best_ang - 2.0 * dt;
                    let mut b = best_ang + 2.0 * dt;
                    let mut c = b - (b - a) * inv_phi;
                    let mut d = a + (b - a) * inv_phi;
                    let mut fc = excess(c);
                    let mut fd = excess(d);
                    for _ in 0..28 {
                        if fc < fd {
                            b = d;
                            d = c;
                            fd = fc;
                            c = b - (b - a) * inv_phi;
                            fc = excess(c);
                        } else {
                            a = c;
                            c = d;
                            fc = fd;
                            d = a + (b - a) * inv_phi;
                            fd = excess(d);
                        }
                    }
                    let opt = 0.5 * (a + b);
                    if excess(opt) <= 1.0 {
                        raw.push(norm_ang(opt));
                        raw.push(norm_ang(opt + std::f64::consts::PI));
                    }
                }

            // 1. Align top longest convex-hull edges to 0, 90, 180, 270 degrees AND sheet diagonals
            let mut edge_angles: Vec<(f64, f64)> = Vec::with_capacity(hull.len());
            for i in 0..hull.len() {
                let e = hull[(i + 1) % hull.len()] - hull[i];
                let len = e.norm();
                if len > 1e-6 {
                    edge_angles.push((len, e.y.atan2(e.x)));
                }
            }
            edge_angles.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

            let needs_sheet_diag =
                !hull.is_empty() && b0.width().hypot(b0.height()) > sheet_w.min(sheet_l) * 0.96;
            let poly_a = polygon_area(vertices);
            let mut best_mbr_area = f64::INFINITY;
            let mut best_mbr_base = 0.0_f64;
            let mut best_mbr_w = 1.0_f64;
            let mut best_mbr_h = 1.0_f64;
            let box_dims_at = |ang: f64| -> (f64, f64) {
                let (s, c) = ang.sin_cos();
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for &p in &hull {
                    let rx = c * p.x - s * p.y;
                    let ry = s * p.x + c * p.y;
                    min_x = min_x.min(rx);
                    max_x = max_x.max(rx);
                    min_y = min_y.min(ry);
                    max_y = max_y.max(ry);
                }
                ((max_x - min_x).max(1e-6), (max_y - min_y).max(1e-6))
            };
            for &(_, ea) in &edge_angles {
                let base = -ea;
                let (bw, bh) = box_dims_at(base);
                let ba = bw * bh;
                if ba < best_mbr_area {
                    best_mbr_area = ba;
                    best_mbr_base = base;
                    best_mbr_w = bw;
                    best_mbr_h = bh;
                }
            }
            // Normalize `best_mbr_base` so index 0 is horizontal-major (`width >= height`) along L = 6000
            if best_mbr_h > best_mbr_w {
                best_mbr_base = norm_ang(best_mbr_base + std::f64::consts::FRAC_PI_2);
                std::mem::swap(&mut best_mbr_w, &mut best_mbr_h);
            }
            let mbr_fill = if best_mbr_area.is_finite() && best_mbr_area > 1e-6 {
                poly_a / best_mbr_area
            } else {
                0.0
            };
            let mbr_aspect = best_mbr_w / best_mbr_h.max(1e-6);

            // Near-rectangular strips/waistbands (`mbr_fill >= 0.93`) only ever want their 4 exact orthogonal MBR orientations!
            if !needs_sheet_diag && mbr_fill >= 0.93 {
                return vec![
                    norm_ang(best_mbr_base),
                    norm_ang(best_mbr_base + std::f64::consts::FRAC_PI_2),
                    norm_ang(best_mbr_base + std::f64::consts::PI),
                    norm_ang(best_mbr_base + 3.0 * std::f64::consts::FRAC_PI_2),
                ];
            }

            // Always put the 4 exact orthogonal MBR orientations FIRST so elongated garment panels
            // never get crowded out by slanted hull edges or 45-deg bloated tilts!
            raw.push(norm_ang(best_mbr_base));
            raw.push(norm_ang(best_mbr_base + std::f64::consts::PI));
            raw.push(norm_ang(best_mbr_base + std::f64::consts::FRAC_PI_2));
            raw.push(norm_ang(best_mbr_base + 3.0 * std::f64::consts::FRAC_PI_2));

            let diag = sheet_w.atan2(sheet_l);
            let max_bloat_area = if needs_sheet_diag || mbr_aspect < 1.35 {
                f64::INFINITY
            } else {
                best_mbr_area * 1.28
            };
            for (idx, &(_, ea)) in edge_angles.iter().take(6).enumerate() {
                let base = -ea;
                let (bw, bh) = box_dims_at(base);
                if bw * bh <= max_bloat_area {
                    raw.push(norm_ang(base));
                    raw.push(norm_ang(base + std::f64::consts::PI));
                    raw.push(norm_ang(base + std::f64::consts::FRAC_PI_2));
                    raw.push(norm_ang(base + 3.0 * std::f64::consts::FRAC_PI_2));
                }
                if idx == 0 && needs_sheet_diag {
                    raw.push(norm_ang(base + diag));
                    raw.push(norm_ang(base - diag));
                    raw.push(norm_ang(base + std::f64::consts::PI + diag));
                    raw.push(norm_ang(base + std::f64::consts::PI - diag));
                    // Fine +/- 2.5 deg sweep around diagonal ONLY for sheet-spanning beams (> W)
                    for delta_deg in [-2.5_f64, -1.5, -0.75, 0.75, 1.5, 2.5] {
                        let d = delta_deg.to_radians();
                        raw.push(norm_ang(base + diag + d));
                        raw.push(norm_ang(base - diag + d));
                    }
                }
            }

            // Fine taper-nesting angles around `best_mbr_base` for tapered/concave garment panels
            if !needs_sheet_diag && mbr_fill < 0.86 {
                for delta_deg in [-7.0_f64, -3.5, 3.5, 7.0] {
                    let a = norm_ang(best_mbr_base + delta_deg.to_radians());
                    let (bw, bh) = box_dims_at(a);
                    if bw * bh <= max_bloat_area {
                        raw.push(a);
                        raw.push(norm_ang(a + std::f64::consts::PI));
                    }
                }
            }

            // 2. Uniform angles across [0, 2*pi), filtered to reject 45-deg AABB bloat on elongated panels
            let k = uniform_count.clamp(4, 8);
            for i in 0..k {
                let a = (two_pi * (i as f64)) / (k as f64);
                let (bw, bh) = box_dims_at(a);
                if bw * bh <= max_bloat_area {
                    raw.push(a);
                }
            }

            // Deduplicate within 0.012 rad (~0.7 deg), preserving priority order (exact diagonal fit stays first)
            let mut dedup: Vec<f64> = Vec::with_capacity(raw.len());
            for a in raw {
                let clash = dedup.iter().any(|&b| {
                    let diff = (a - b).abs();
                    diff < 0.012 || (two_pi - diff) < 0.012
                });
                if !clash {
                    dedup.push(a);
                }
            }
            dedup
        }
    }
}

/// Precomputed complementary 180-degree self-interlocking pair offset for polygons with quantity >= 2
/// or high bounding-box waste (e.g. L-shapes, wedges, curved trouser legs).
#[derive(Clone, Debug)]
pub struct SelfPairTemplate {
    pub spec_idx: usize,
    pub base_theta: f64,
    pub partner_theta: f64,
    pub rel_offset: Vec2,
    pub box_delta_min: Vec2,
    pub combined_aabb: Aabb,
    pub efficiency_gain: f64,
}

/// Precomputed asymmetric pocket-mate nesting (`Conv(Host) \ Host`): places a small piece
/// inside a larger concave piece's cavity for near-zero extra bounding box area in Stage 1,
/// while keeping both pieces independent so Stage 2 Sparrow can freely adjust or unbind them.
#[derive(Clone, Debug)]
pub struct PocketMateTemplate {
    pub host_spec: usize,
    pub guest_spec: usize,
    pub host_theta: f64,
    pub guest_theta: f64,
    pub rel_offset: Vec2,
    pub saved_area: f64,
}

/// Precomputed heterogeneous 2-panel super-brick `(spec_a @ theta_a, spec_b @ theta_b + offset_b)`:
/// captures chiral left/right garment pairs (mirror panels supplied as separate piece specs) and
/// complementary tapered panels under pure rigid `SO(2)` rotation (zero flipping).
#[derive(Clone, Debug)]
pub struct PeerPairTemplate {
    pub spec_a: usize,
    pub spec_b: usize,
    pub theta_a: f64,
    pub theta_b: f64,
    pub offset_b: Vec2,
    pub comb_w: f64,
    pub comb_h: f64,
    pub combined_fill: f64,
    pub fill_gain: f64,
}

#[inline]
fn angle_near(a: f64, b: f64, tol: f64) -> bool {
    let d = (a - b).abs().rem_euclid(std::f64::consts::TAU);
    d <= tol || (std::f64::consts::TAU - d) <= tol
}

/// Detects an interlocking half-period rotation phase (`PI / k`) for radial concave shapes
/// such as even-pointed stars (8-point star -> 22.5 deg) or wavy gears (12 waves -> 15 deg),
/// where a 180-deg flip maps teeth onto teeth instead of teeth into valleys.
pub fn detect_radial_interlock_phase(poly: &[Vec2], area: f64, pivot: Vec2) -> Option<f64> {
    if poly.len() < 8 {
        return None;
    }
    let hull = convex_hull(poly);
    if hull.len() < 4 {
        return None;
    }
    let hull_area = polygon_area(&hull);
    if hull_area <= 1e-6 {
        return None;
    }
    let solidity = area / hull_area;
    if solidity >= 0.87 {
        return None;
    }
    let hb = Aabb::from_points(&hull);
    let aspect = hb.width().max(hb.height()) / hb.width().min(hb.height()).max(1e-6);
    if aspect > 1.38 {
        return None;
    }

    // Count distinct radial peaks around pivot (merging hull vertices within 10 deg)
    let mut peak_angs: Vec<f64> = Vec::with_capacity(hull.len());
    let mut max_r = 0.0_f64;
    for &p in &hull {
        max_r = max_r.max(p.dist(pivot));
    }
    if max_r <= 1e-6 {
        return None;
    }
    for &p in &hull {
        let d = p - pivot;
        if d.norm() >= 0.78 * max_r {
            let a = d.y.atan2(d.x).rem_euclid(std::f64::consts::TAU);
            if !peak_angs.iter().any(|&b| angle_near(a, b, 0.16)) {
                peak_angs.push(a);
            }
        }
    }
    let k = peak_angs.len();
    if !(4..=24).contains(&k) {
        return None;
    }
    // Half-tooth phase shift = PI / k (e.g. 22.5 deg for 8-star, 15 deg for 12-tooth gear, 45 deg for 4-cross)
    let phase = std::f64::consts::PI / (k as f64);
    if phase > 0.06 && (std::f64::consts::PI - phase) > 0.06 {
        Some(phase)
    } else {
        None
    }
}

/// Discovers compact self-interlocking pairs:
/// - `180 deg` anti-parallel docking (e.g. tapered trouser legs / trapezoids / L-shapes forming a rectangle)
/// - `0 deg` parallel spoon-stacking (e.g. curved waistbands / C-arcs nesting into each other)
/// Uses AABB-center alignment + multi-offset binary contact search so tapered pieces with off-center pivots
/// align flush instead of jutting out horizontally.
pub fn discover_self_pairs(
    spec_idx: usize,
    poly: &[Vec2],
    area: f64,
    pivot: Vec2,
    angles: &[f64],
    continuous_rot: bool,
    safe_gap: f64,
    deadline: Instant,
) -> Option<SelfPairTemplate> {
    if poly.len() < 3 || Instant::now() >= deadline {
        return None;
    }
    let mut best: Option<(f64, SelfPairTemplate)> = None;
    let mut poly_a = Vec::with_capacity(poly.len());
    let mut poly_b0 = Vec::with_capacity(poly.len());
    let mut poly_b = Vec::with_capacity(poly.len());

    // Measure the piece's TRUE best single-piece MBR fill ratio across candidate angles
    // so tilted low-fill orientations never fake a high `pair_eff - single_eff`!
    let mut best_single_eff = 0.0_f64;
    for &th in angles {
        RigidTransform::around_pivot(th, pivot, Vec2::ZERO).apply_into(poly, &mut poly_a);
        let b = Aabb::from_points(&poly_a);
        let eff = area / (b.width() * b.height()).max(1e-6);
        if eff > best_single_eff {
            best_single_eff = eff;
        }
    }
    if best_single_eff > 0.92 {
        return None;
    }
    // Prioritize horizontal-major orientations among the top candidate angles
    let mut try_thetas: Vec<f64> = Vec::with_capacity(12);
    for &th in angles.iter().take(12) {
        let tf = RigidTransform::around_pivot(th, pivot, Vec2::ZERO);
        tf.apply_into(poly, &mut poly_a);
        let b = Aabb::from_points(&poly_a);
        if b.width() >= b.height() * 0.92 && try_thetas.len() < 6 {
            try_thetas.push(th);
        }
    }
    let heavy_poly = poly.len() > 96;
    let max_thetas = if heavy_poly { 4usize } else { 10usize };
    for &th in angles.iter().take(10) {
        if try_thetas.len() >= max_thetas {
            break;
        }
        if !try_thetas.iter().any(|&x| angle_near(x, th, 0.015)) {
            try_thetas.push(th);
        }
    }
    try_thetas.truncate(max_thetas);

    for &theta in &try_thetas {
        if Instant::now() >= deadline {
            break;
        }
        let tf_a = RigidTransform::around_pivot(theta, pivot, Vec2::ZERO);
        tf_a.apply_into(poly, &mut poly_a);
        let mut chunks_a = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
        let na_chunks = build_edge_chunks(&poly_a, &mut chunks_a);
        let ca = &chunks_a[..na_chunks];
        let box_a = Aabb::from_points(&poly_a);
        let w = box_a.width();
        let h = box_a.height();
        let single_eff = area / (w * h).max(1e-6);
        if single_eff > 0.91 {
            continue;
        }
        let center_a = Vec2::new(0.5 * (box_a.min_x + box_a.max_x), 0.5 * (box_a.min_y + box_a.max_y));

        let pi_theta = (theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU);
        let allow_180 = continuous_rot || angles.iter().any(|&a| angle_near(a, pi_theta, 0.02));
        let mut partner_thetas = Vec::with_capacity(3);
        if allow_180 {
            partner_thetas.push(pi_theta);
        }
        partner_thetas.push(theta); // 0-deg parallel spoon-stacking for curved arcs
        if continuous_rot {
            if let Some(phase) = detect_radial_interlock_phase(poly, area, pivot) {
                let ph_theta = (theta + phase).rem_euclid(std::f64::consts::TAU);
                if !partner_thetas.iter().any(|&x| angle_near(x, ph_theta, 0.03)) {
                    partner_thetas.push(ph_theta);
                }
            }
        }

        for partner_theta in partner_thetas {
            let tf_b0 = RigidTransform::around_pivot(partner_theta, pivot, Vec2::ZERO);
            tf_b0.apply_into(poly, &mut poly_b0);
            let box_b0 = Aabb::from_points(&poly_b0);
            let center_b0 = Vec2::new(
                0.5 * (box_b0.min_x + box_b0.max_x),
                0.5 * (box_b0.min_y + box_b0.max_y),
            );
            let base_align = center_a - center_b0;
            let max_dy = 0.5 * (h + box_b0.height()) + safe_gap + 2.0;
            let max_dx = 0.5 * (w + box_b0.width()) + safe_gap + 2.0;

            let mut eval_dock = |along_y: bool, sgn: f64, lat_frac: f64| {
                let mut lo = 0.0_f64;
                let mut hi = if along_y { max_dy } else { max_dx };
                let make_off = |t: f64| -> Vec2 {
                    if along_y {
                        base_align + Vec2::new(lat_frac * w, sgn * t)
                    } else {
                        base_align + Vec2::new(sgn * t, lat_frac * h)
                    }
                };
                // Check if t = 0 is already valid (deep hollow frame)
                let off0 = make_off(0.0);
                RigidTransform::around_pivot(partner_theta, pivot, off0).apply_into(poly, &mut poly_b);
                if poly_pair_clear(&poly_a, ca, &poly_b, safe_gap) {
                    hi = 0.0;
                } else {
                    let b_steps = if heavy_poly { 10 } else { 14 };
                    for _ in 0..b_steps {
                        let mid = 0.5 * (lo + hi);
                        let off = make_off(mid);
                        RigidTransform::around_pivot(partner_theta, pivot, off)
                            .apply_into(poly, &mut poly_b);
                        if poly_pair_clear(&poly_a, ca, &poly_b, safe_gap) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                }
                let mut base_off = make_off(hi);
                // Second-axis orthogonal tightening: pull lateral overhang inward into tapered/concave notches!
                if lat_frac.abs() > 1e-4 {
                    let ortho_span = if along_y {
                        lat_frac.abs() * w
                    } else {
                        lat_frac.abs() * h
                    };
                    let ortho_dir = if along_y {
                        Vec2::new(-lat_frac.signum(), 0.0)
                    } else {
                        Vec2::new(0.0, -lat_frac.signum())
                    };
                    let mut o_good = 0.0_f64;
                    let mut o_bad = ortho_span;
                    let o_steps = if heavy_poly { 5 } else { 8 };
                    for _ in 0..o_steps {
                        let mid = 0.5 * (o_good + o_bad);
                        let try_off = base_off + ortho_dir * mid;
                        RigidTransform::around_pivot(partner_theta, pivot, try_off)
                            .apply_into(poly, &mut poly_b);
                        if poly_pair_clear(&poly_a, ca, &poly_b, safe_gap) {
                            o_good = mid;
                        } else {
                            o_bad = mid;
                        }
                    }
                    if o_good > 1e-4 {
                        base_off = base_off + ortho_dir * o_good;
                    }
                }
                // Small lateral tweak around docked contact
                let lat_step = if along_y { 0.025 * w } else { 0.025 * h };
                let tweaks: &[f64] = if heavy_poly {
                    &[0.0]
                } else {
                    &[0.0, -lat_step, lat_step]
                };
                for &tweak in tweaks {
                    let off = if along_y {
                        base_off + Vec2::new(tweak, 0.0)
                    } else {
                        base_off + Vec2::new(0.0, tweak)
                    };
                    RigidTransform::around_pivot(partner_theta, pivot, off)
                        .apply_into(poly, &mut poly_b);
                    if !poly_pair_clear(&poly_a, ca, &poly_b, safe_gap) {
                        continue;
                    }
                    let box_b = Aabb::from_points(&poly_b);
                    let comb = Aabb {
                        min_x: box_a.min_x.min(box_b.min_x),
                        min_y: box_a.min_y.min(box_b.min_y),
                        max_x: box_a.max_x.max(box_b.max_x),
                        max_y: box_a.max_y.max(box_b.max_y),
                    };
                    if comb.height() > 1498.0 || comb.width() > 5998.0 {
                        continue;
                    }
                    let pair_eff = (2.0 * area) / (comb.width() * comb.height()).max(1e-6);
                    let true_gain = pair_eff - best_single_eff;
                    // Rank by actual pair packing density (`pair_eff`), horizontal grain alignment, and W = 1500 row fit
                    let horiz_bonus = if comb.width() >= comb.height() { 0.020 } else { 0.0 };
                    let rows_fit = (1501.0 / (comb.height() + safe_gap)).floor().max(1.0);
                    let w_fill = ((rows_fit * comb.height()) / 1500.0).clamp(0.0, 1.0);
                    let rank = pair_eff + horiz_bonus + 0.035 * w_fill;
                    // Normalize pair order using TRUE bounding-box min corner overhang (`box_b.min - box_a.min`),
                    // NEVER `off` (which includes 180-deg centroid shift!), so an anchor at (x=0, y=0) always places its partner inside (+x, +y)!
                    let dx_box = box_b.min_x - box_a.min_x;
                    let dy_box = box_b.min_y - box_a.min_y;
                    let swap_ab = if dx_box.abs() > dy_box.abs() {
                        dx_box < 0.0
                    } else {
                        dy_box < -1.0 || (dy_box.abs() <= 1.0 && dx_box < 0.0)
                    };
                    let (b_th, p_th, norm_off, norm_bdelta, norm_comb) = if swap_ab {
                        (
                            partner_theta,
                            theta,
                            Vec2::new(-off.x, -off.y),
                            Vec2::new(-dx_box, -dy_box),
                            Aabb {
                                min_x: comb.min_x - off.x,
                                min_y: comb.min_y - off.y,
                                max_x: comb.max_x - off.x,
                                max_y: comb.max_y - off.y,
                            },
                        )
                    } else {
                        (
                            theta,
                            partner_theta,
                            off,
                            Vec2::new(dx_box, dy_box),
                            comb,
                        )
                    };
                    // Reject pairs where normalized partner still overhangs left of anchor (`norm_bdelta.x < -8 mm`) and would fail at x = 0
                    if norm_bdelta.x < -8.0 {
                        continue;
                    }
                    if true_gain > 0.045 && best.as_ref().is_none_or(|(br, _)| rank > *br) {
                        best = Some((
                            rank,
                            SelfPairTemplate {
                                spec_idx,
                                base_theta: b_th,
                                partner_theta: p_th,
                                rel_offset: norm_off,
                                box_delta_min: norm_bdelta,
                                combined_aabb: norm_comb,
                                efficiency_gain: true_gain,
                            },
                        ));
                    }
                }
            };

            let fracs_y: &[f64] = if heavy_poly {
                &[-0.18, 0.0, 0.18]
            } else {
                &[-0.42, -0.28, -0.15, -0.06, 0.0, 0.06, 0.15, 0.28, 0.42]
            };
            let fracs_x: &[f64] = if heavy_poly {
                &[-0.14, 0.0, 0.14]
            } else {
                &[-0.36, -0.22, -0.10, -0.02, 0.0, 0.02, 0.10, 0.22, 0.36]
            };
            for &frac in fracs_y {
                if Instant::now() >= deadline {
                    break;
                }
                eval_dock(true, 1.0, frac);
                eval_dock(true, -1.0, frac);
            }
            for &frac in fracs_x {
                if Instant::now() >= deadline {
                    break;
                }
                eval_dock(false, 1.0, frac);
                eval_dock(false, -1.0, frac);
            }
        }
    }
    best.map(|(_, tpl)| tpl)
}

/// Discovers an asymmetric pocket-mate placement where a smaller `guest` piece fits inside
/// a concave `host` polygon's convex-hull cavity (`Conv(host) \ host`) at distance >= `safe_gap`
/// Discovers up to `max_slots` mutually non-overlapping asymmetric pocket-mate placements where
/// smaller `guest` instances fit inside a concave `host` polygon's convex-hull cavity (`Conv(host) \ host`)
/// at distance >= `safe_gap` with minimal bounding-box expansion.
/// Unlike naive area-ratio checks, this allows dense inserts whose area exceeds `host_area` (e.g. a solid
/// rectangle inside a thin U/C frame) as long as `guest_area <= pocket_budget * 0.94`, and aligns guests
/// by their rotated AABB center so off-center concave guests (Russian-doll C-frames) seat cleanly.
#[allow(clippy::too_many_arguments)]
pub fn discover_pocket_mates(
    host_spec: usize,
    host_poly: &[Vec2],
    host_area: f64,
    host_pivot: Vec2,
    host_angles: &[f64],
    guest_spec: usize,
    guest_shape: &Shape,
    guest_clean_poly: &[Vec2],
    guest_area: f64,
    guest_pivot: Vec2,
    guest_angles: &[f64],
    max_slots: usize,
    safe_gap: f64,
    deadline: Instant,
) -> Vec<PocketMateTemplate> {
    if host_poly.len() < 4 || max_slots == 0 || Instant::now() >= deadline {
        return Vec::new();
    }
    let base_hull = convex_hull(host_poly);
    let conv_area = polygon_area(&base_hull);
    let pocket_budget = (conv_area - host_area).max(0.0);
    if conv_area <= 1e-6 || (host_area / conv_area) >= 0.86 || guest_area > pocket_budget * 0.94 {
        return Vec::new();
    }

    // Fast O(1) inscribed-circle clearance gate (relaxed for concave guests like nested U/C frames)
    let guest_min_r = match guest_shape {
        Shape::Circle { radius } => *radius + safe_gap * 0.95,
        Shape::Polygon { .. } => (guest_area / std::f64::consts::PI).sqrt() * 0.30 + safe_gap * 0.5,
    };
    let mut rot_host = Vec::with_capacity(host_poly.len());
    let mut rot_guest0 = Vec::with_capacity(guest_clean_poly.len());
    let mut rot_guest = Vec::with_capacity(guest_clean_poly.len());
    let mut best_group: (f64, Vec<PocketMateTemplate>) = (0.0, Vec::new());

    let heavy = host_poly.len() > 80 || guest_clean_poly.len() > 80;
    let nx = if heavy { 11usize } else { 15usize };
    let ny = if heavy { 11usize } else { 15usize };

    for &h_theta in host_angles.iter().take(if heavy { 2 } else { 4 }) {
        if Instant::now() >= deadline {
            break;
        }
        let tf_h = RigidTransform::around_pivot(h_theta, host_pivot, Vec2::ZERO);
        tf_h.apply_into(host_poly, &mut rot_host);
        let mut chunks_h = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
        let nh_c = build_edge_chunks(&rot_host, &mut chunks_h);
        let ch = &chunks_h[..nh_c];
        let box_h = Aabb::from_points(&rot_host);
        let hull_h = convex_hull(&rot_host);
        let box_h_area = box_h.width() * box_h.height();

        let mut cav_pts: Vec<(f64, Vec2)> = Vec::with_capacity(nx * ny / 2);
        let mut cav_box = Aabb::EMPTY;
        for ix in 1..nx {
            let px = box_h.min_x + box_h.width() * (ix as f64) / (nx as f64);
            for iy in 1..ny {
                let py = box_h.min_y + box_h.height() * (iy as f64) / (ny as f64);
                let pt = Vec2::new(px, py);
                if point_in_polygon(pt, &hull_h) && !point_in_polygon(pt, &rot_host) {
                    cav_box.min_x = cav_box.min_x.min(px);
                    cav_box.max_x = cav_box.max_x.max(px);
                    cav_box.min_y = cav_box.min_y.min(py);
                    cav_box.max_y = cav_box.max_y.max(py);
                    let clr = point_to_polygon_boundary_dist(pt, &rot_host);
                    if clr >= guest_min_r {
                        cav_pts.push((clr, pt));
                    }
                }
            }
        }
        if cav_pts.is_empty() && cav_box.min_x > cav_box.max_x {
            continue;
        }
        cav_pts.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        // Pick diverse cavity seeds: cavity AABB center first (ideal for deep U/C frames),
        // followed by spatially separated high-clearance peaks (ideal for multi-valley stars/combs/crosses).
        let mut seeds: Vec<Vec2> = Vec::with_capacity(8);
        if cav_box.min_x <= cav_box.max_x {
            let cav_c = Vec2::new(
                0.5 * (cav_box.min_x + cav_box.max_x),
                0.5 * (cav_box.min_y + cav_box.max_y),
            );
            if point_in_polygon(cav_c, &hull_h) && !point_in_polygon(cav_c, &rot_host) {
                seeds.push(cav_c);
            }
        }
        let min_seed_sep = (guest_min_r * 1.35).max(16.0);
        for &(_, pt) in &cav_pts {
            if seeds.len() >= 7 {
                break;
            }
            if !seeds.iter().any(|&s| s.dist(pt) < min_seed_sep) {
                seeds.push(pt);
            }
        }
        if seeds.is_empty() {
            continue;
        }

        let step1 = (box_h.width().min(box_h.height()) * 0.035).clamp(2.0, 12.0);
        let step2 = step1 * 2.2;
        let mut accepted: Vec<(PocketMateTemplate, Vec<Vec2>, Vec2, Aabb)> = Vec::new();

        for &seed_pt in &seeds {
            if accepted.len() >= max_slots || Instant::now() >= deadline {
                break;
            }
            let mut best_slot: Option<(PocketMateTemplate, Vec<Vec2>, Vec2, Aabb)> = None;

            for &g_theta in guest_angles.iter().take(if heavy { 4 } else { 8 }) {
                let (bg0, g_box_center) = match guest_shape {
                    Shape::Circle { radius } => (Aabb::from_circle(Vec2::ZERO, *radius), Vec2::ZERO),
                    Shape::Polygon { .. } => {
                        RigidTransform::around_pivot(g_theta, guest_pivot, Vec2::ZERO)
                            .apply_into(guest_clean_poly, &mut rot_guest0);
                        let b = Aabb::from_points(&rot_guest0);
                        (
                            b,
                            Vec2::new(0.5 * (b.min_x + b.max_x), 0.5 * (b.min_y + b.max_y)),
                        )
                    }
                };
                if bg0.width() > box_h.width() * 1.15 || bg0.height() > box_h.height() * 1.15 {
                    continue;
                }
                let base_off = seed_pt - g_box_center;

                let fits_at = |cand_off: Vec2, rg: &mut Vec<Vec2>| -> (bool, Aabb) {
                    let (ok_host, bg) = match guest_shape {
                        Shape::Circle { radius } => {
                            let d = polygon_circle_dist(&rot_host, cand_off, *radius);
                            (d >= safe_gap, Aabb::from_circle(cand_off, *radius))
                        }
                        Shape::Polygon { .. } => {
                            let tf_g = RigidTransform::around_pivot(g_theta, guest_pivot, cand_off);
                            tf_g.apply_into(guest_clean_poly, rg);
                            let bg = Aabb::from_points(rg);
                            if !bg.intersects(box_h) {
                                (false, bg)
                            } else {
                                (poly_pair_clear(&rot_host, ch, rg, safe_gap), bg)
                            }
                        }
                    };
                    if !ok_host {
                        return (false, bg);
                    }
                    // Verify mutual clearance against already-accepted slots in this host
                    for (_, prev_poly, prev_c, prev_box) in &accepted {
                        if !bg.expanded(safe_gap).intersects(*prev_box) {
                            continue;
                        }
                        let clear = match guest_shape {
                            Shape::Circle { radius } => {
                                circle_circle_dist(cand_off, *radius, *prev_c, *radius) >= safe_gap
                            }
                            Shape::Polygon { .. } => {
                                let mut cp = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
                                let np = build_edge_chunks(prev_poly, &mut cp);
                                poly_pair_clear(prev_poly, &cp[..np], rg, safe_gap)
                            }
                        };
                        if !clear {
                            return (false, bg);
                        }
                    }
                    (true, bg)
                };

                let deltas = [
                    Vec2::ZERO,
                    Vec2::new(step1, 0.0),
                    Vec2::new(-step1, 0.0),
                    Vec2::new(0.0, step1),
                    Vec2::new(0.0, -step1),
                    Vec2::new(step2, 0.0),
                    Vec2::new(-step2, 0.0),
                    Vec2::new(0.0, step2),
                    Vec2::new(0.0, -step2),
                ];

                for &delta in &deltas {
                    let mut off = base_off + delta;
                    let (ok0, _) = fits_at(off, &mut rot_guest);
                    if !ok0 {
                        continue;
                    }
                    // Binary tuck toward host pivot (0, 0) to seat guest deeper into concave pocket
                    let mut lo = 0.25_f64;
                    let mut hi = 1.0_f64;
                    for _ in 0..6 {
                        let mid = 0.5 * (lo + hi);
                        if fits_at(off * mid, &mut rot_guest).0 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    off = off * hi;
                    let (ok, box_g) = fits_at(off, &mut rot_guest);
                    if !ok {
                        continue;
                    }
                    let comb = Aabb {
                        min_x: box_h.min_x.min(box_g.min_x),
                        min_y: box_h.min_y.min(box_g.min_y),
                        max_x: box_h.max_x.max(box_g.max_x),
                        max_y: box_h.max_y.max(box_g.max_y),
                    };
                    let extra_box = (comb.width() * comb.height() - box_h_area).max(0.0);
                    let guest_box_area = (box_g.width() * box_g.height()).max(guest_area);
                    let saved = guest_box_area - extra_box;
                    if extra_box <= guest_area * 0.45
                        && saved > guest_area * 0.45
                        && best_slot
                            .as_ref()
                            .is_none_or(|(b, _, _, _)| saved > b.saved_area)
                    {
                        best_slot = Some((
                            PocketMateTemplate {
                                host_spec,
                                guest_spec,
                                host_theta: h_theta,
                                guest_theta: g_theta,
                                rel_offset: off,
                                saved_area: saved,
                            },
                            rot_guest.clone(),
                            off,
                            box_g,
                        ));
                    }
                }
            }

            if let Some(slot) = best_slot {
                accepted.push(slot);
            }
        }

        if !accepted.is_empty() {
            let total_saved: f64 = accepted.iter().map(|(pm, _, _, _)| pm.saved_area).sum();
            if total_saved > best_group.0 {
                best_group = (
                    total_saved,
                    accepted.into_iter().map(|(pm, _, _, _)| pm).collect(),
                );
            }
        }
    }
    best_group.1
}

/// Discovers a single best asymmetric pocket-mate placement (wrapper over `discover_pocket_mates`).
#[allow(clippy::too_many_arguments)]
pub fn discover_pocket_mate(
    host_spec: usize,
    host_poly: &[Vec2],
    host_area: f64,
    host_pivot: Vec2,
    host_angles: &[f64],
    guest_spec: usize,
    guest_shape: &Shape,
    guest_clean_poly: &[Vec2],
    guest_area: f64,
    guest_pivot: Vec2,
    guest_angles: &[f64],
    safe_gap: f64,
    deadline: Instant,
) -> Option<PocketMateTemplate> {
    discover_pocket_mates(
        host_spec,
        host_poly,
        host_area,
        host_pivot,
        host_angles,
        guest_spec,
        guest_shape,
        guest_clean_poly,
        guest_area,
        guest_pivot,
        guest_angles,
        1,
        safe_gap,
        deadline,
    )
    .into_iter()
    .next()
}

/// Discovers a heterogeneous complementary pair between two distinct polygons (`host_area >= guest_area`,
/// e.g. left and right trouser panels with separate `piece_id`s and `quantity == 1`) stacked vertically
/// so their slanted/tapered edges interlock without protruding past `host`'s horizontal span.
#[allow(clippy::too_many_arguments)]
pub fn discover_hetero_mate(
    host_spec: usize,
    host_poly: &[Vec2],
    host_area: f64,
    host_pivot: Vec2,
    host_angles: &[f64],
    guest_spec: usize,
    guest_poly: &[Vec2],
    guest_area: f64,
    guest_pivot: Vec2,
    guest_angles: &[f64],
    sheet_w: f64,
    safe_gap: f64,
    deadline: Instant,
) -> Option<PocketMateTemplate> {
    if host_poly.len() < 3
        || guest_poly.len() < 3
        || guest_area > host_area + 1e-6
        || guest_area < host_area * 0.25
        || Instant::now() >= deadline
    {
        return None;
    }
    let heavy = host_poly.len() + guest_poly.len() > 160;
    let mut rot_h = Vec::with_capacity(host_poly.len());
    let mut rot_g0 = Vec::with_capacity(guest_poly.len());
    let mut rot_g = Vec::with_capacity(guest_poly.len());
    let mut best: Option<PocketMateTemplate> = None;

    for &h_theta in host_angles.iter().take(if heavy { 2 } else { 4 }) {
        if Instant::now() >= deadline {
            break;
        }
        RigidTransform::around_pivot(h_theta, host_pivot, Vec2::ZERO)
            .apply_into(host_poly, &mut rot_h);
        let mut chunks_h = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
        let nh_c = build_edge_chunks(&rot_h, &mut chunks_h);
        let ch = &chunks_h[..nh_c];
        let box_h = Aabb::from_points(&rot_h);
        let wh = box_h.width();
        let hh = box_h.height();
        if wh < hh * 0.85 || (host_area / (wh * hh).max(1e-6)) > 0.88 {
            continue;
        }
        let center_h = Vec2::new(0.5 * (box_h.min_x + box_h.max_x), 0.5 * (box_h.min_y + box_h.max_y));

        for &g_theta in guest_angles.iter().take(if heavy { 3 } else { 6 }) {
            if Instant::now() >= deadline {
                break;
            }
            RigidTransform::around_pivot(g_theta, guest_pivot, Vec2::ZERO)
                .apply_into(guest_poly, &mut rot_g0);
            let box_g0 = Aabb::from_points(&rot_g0);
            let wg = box_g0.width();
            let hg = box_g0.height();
            if wg > wh * 1.08 || hh + hg > sheet_w * 0.95 {
                continue;
            }
            let indep_box = wh.max(wg) * (hh + hg + safe_gap);
            let indep_eff = (host_area + guest_area) / indep_box.max(1e-6);
            let center_g0 = Vec2::new(
                0.5 * (box_g0.min_x + box_g0.max_x),
                0.5 * (box_g0.min_y + box_g0.max_y),
            );
            let base_align = center_h - center_g0;
            let max_dy = 0.5 * (hh + hg) + safe_gap + 2.0;

            let fracs: &[f64] = if heavy {
                &[-0.12, 0.0, 0.12]
            } else {
                &[-0.20, -0.08, 0.0, 0.08, 0.20]
            };
            for &frac in fracs {
                for sgn in [1.0_f64, -1.0_f64] {
                    let mut lo = 0.0_f64;
                    let mut hi = max_dy;
                    let b_steps = if heavy { 10 } else { 13 };
                    for _ in 0..b_steps {
                        let mid = 0.5 * (lo + hi);
                        let off = base_align + Vec2::new(frac * wh, sgn * mid);
                        RigidTransform::around_pivot(g_theta, guest_pivot, off)
                            .apply_into(guest_poly, &mut rot_g);
                        if poly_pair_clear(&rot_h, ch, &rot_g, safe_gap) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    let mut off = base_align + Vec2::new(frac * wh, sgn * hi);
                    if frac.abs() > 1e-4 {
                        let ortho_dir = Vec2::new(-frac.signum(), 0.0);
                        let mut o_good = 0.0_f64;
                        let mut o_bad = frac.abs() * wh;
                        for _ in 0..(if heavy { 5 } else { 7 }) {
                            let mid = 0.5 * (o_good + o_bad);
                            let try_off = off + ortho_dir * mid;
                            RigidTransform::around_pivot(g_theta, guest_pivot, try_off)
                                .apply_into(guest_poly, &mut rot_g);
                            if poly_pair_clear(&rot_h, ch, &rot_g, safe_gap) {
                                o_good = mid;
                            } else {
                                o_bad = mid;
                            }
                        }
                        if o_good > 1e-4 {
                            off = off + ortho_dir * o_good;
                        }
                    }
                    RigidTransform::around_pivot(g_theta, guest_pivot, off)
                        .apply_into(guest_poly, &mut rot_g);
                    if !poly_pair_clear(&rot_h, ch, &rot_g, safe_gap) {
                        continue;
                    }
                    let box_g = Aabb::from_points(&rot_g);
                    let comb = Aabb {
                        min_x: box_h.min_x.min(box_g.min_x),
                        min_y: box_h.min_y.min(box_g.min_y),
                        max_x: box_h.max_x.max(box_g.max_x),
                        max_y: box_h.max_y.max(box_g.max_y),
                    };
                    if comb.width() > wh * 1.06 || comb.height() > sheet_w - 2.0 {
                        continue;
                    }
                    let comb_area = comb.width() * comb.height();
                    let comb_eff = (host_area + guest_area) / comb_area.max(1e-6);
                    let saved = indep_box - comb_area;
                    if comb_eff > indep_eff + 0.055
                        && saved > guest_area * 0.14
                        && best.as_ref().is_none_or(|b| saved > b.saved_area)
                    {
                        best = Some(PocketMateTemplate {
                            host_spec,
                            guest_spec,
                            host_theta: h_theta,
                            guest_theta: g_theta,
                            rel_offset: off,
                            saved_area: saved,
                        });
                    }
                }
            }
        }
    }
    best
}

/// Discovers a 3-piece Super-Cluster triad: places a small `guest` piece inside the residual
/// bounding-box corner/crotch notch of a docked `SelfPairTemplate` (`host_a + host_b`) for near-zero
/// extra bounding-box area!
#[allow(clippy::too_many_arguments)]
pub fn discover_pair_pocket_mate(
    host_spec: usize,
    host_poly: &[Vec2],
    host_pivot: Vec2,
    host_pair: &SelfPairTemplate,
    guest_spec: usize,
    guest_shape: &Shape,
    guest_clean_poly: &[Vec2],
    guest_area: f64,
    guest_pivot: Vec2,
    guest_angles: &[f64],
    safe_gap: f64,
    deadline: Instant,
) -> Option<PocketMateTemplate> {
    if host_poly.len() < 3 || Instant::now() >= deadline {
        return None;
    }
    let mut rot_ha = Vec::with_capacity(host_poly.len());
    let mut rot_hb = Vec::with_capacity(host_poly.len());
    RigidTransform::around_pivot(host_pair.base_theta, host_pivot, Vec2::ZERO)
        .apply_into(host_poly, &mut rot_ha);
    RigidTransform::around_pivot(host_pair.partner_theta, host_pivot, host_pair.rel_offset)
        .apply_into(host_poly, &mut rot_hb);
    let box_a = Aabb::from_points(&rot_ha);
    let box_b = Aabb::from_points(&rot_hb);
    let box_ab = Aabb {
        min_x: box_a.min_x.min(box_b.min_x),
        min_y: box_a.min_y.min(box_b.min_y),
        max_x: box_a.max_x.max(box_b.max_x),
        max_y: box_a.max_y.max(box_b.max_y),
    };
    let pair_box_area = box_ab.width() * box_ab.height();
    let host_single_area = polygon_area(&rot_ha);
    let void_budget = (pair_box_area - 2.0 * host_single_area).max(0.0);
    if guest_area > void_budget * 0.72 || guest_area > host_single_area * 0.35 {
        return None;
    }

    let mut chunks_a = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
    let na_c = build_edge_chunks(&rot_ha, &mut chunks_a);
    let ca = &chunks_a[..na_c];
    let mut chunks_b = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
    let nb_c = build_edge_chunks(&rot_hb, &mut chunks_b);
    let cb = &chunks_b[..nb_c];

    let guest_min_r = (guest_area / std::f64::consts::PI).sqrt() * 0.45 + safe_gap;
    let mut seeds: Vec<(f64, Vec2)> = Vec::with_capacity(20);
    let nx = 11usize;
    let ny = 9usize;
    for ix in 1..nx {
        let px = box_ab.min_x + box_ab.width() * (ix as f64) / (nx as f64);
        for iy in 1..ny {
            let py = box_ab.min_y + box_ab.height() * (iy as f64) / (ny as f64);
            let pt = Vec2::new(px, py);
            if !point_in_polygon(pt, &rot_ha) && !point_in_polygon(pt, &rot_hb) {
                let clr = point_to_polygon_boundary_dist(pt, &rot_ha)
                    .min(point_to_polygon_boundary_dist(pt, &rot_hb));
                if clr >= guest_min_r {
                    seeds.push((clr, pt));
                }
            }
        }
    }
    seeds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    seeds.truncate(3);

    let center_ab = Vec2::new(
        0.5 * (box_ab.min_x + box_ab.max_x),
        0.5 * (box_ab.min_y + box_ab.max_y),
    );
    let mut rot_g0 = Vec::with_capacity(guest_clean_poly.len());
    let mut rot_guest = Vec::with_capacity(guest_clean_poly.len());
    let mut cand_pts: Vec<Vec2> = Vec::with_capacity(14);
    let mut best: Option<PocketMateTemplate> = None;

    for &g_theta in guest_angles.iter().take(6) {
        if Instant::now() >= deadline {
            break;
        }
        let bg0 = match guest_shape {
            Shape::Circle { radius } => Aabb::from_circle(Vec2::ZERO, *radius),
            Shape::Polygon { .. } => {
                RigidTransform::around_pivot(g_theta, guest_pivot, Vec2::ZERO)
                    .apply_into(guest_clean_poly, &mut rot_g0);
                Aabb::from_points(&rot_g0)
            }
        };
        if bg0.width() > box_ab.width() || bg0.height() > box_ab.height() {
            continue;
        }
        let x_lo = box_ab.min_x - bg0.min_x;
        let x_hi = box_ab.max_x - bg0.max_x;
        let y_lo = box_ab.min_y - bg0.min_y;
        let y_hi = box_ab.max_y - bg0.max_y;
        let x_mid = 0.5 * (x_lo + x_hi);
        let y_mid = 0.5 * (y_lo + y_hi);

        cand_pts.clear();
        // 4 exact flush corners + 4 flush mid-edges of `box_ab` (`0.0 mm^2` bounding-box expansion!)
        cand_pts.extend_from_slice(&[
            Vec2::new(x_lo, y_lo),
            Vec2::new(x_hi, y_lo),
            Vec2::new(x_lo, y_hi),
            Vec2::new(x_hi, y_hi),
            Vec2::new(x_mid, y_lo),
            Vec2::new(x_mid, y_hi),
            Vec2::new(x_lo, y_mid),
            Vec2::new(x_hi, y_mid),
        ]);
        for &(_, sp) in &seeds {
            cand_pts.push(sp);
        }

        let fits_at = |cand_off: Vec2, rg: &mut Vec<Vec2>| -> (bool, Aabb) {
            match guest_shape {
                Shape::Circle { radius } => {
                    let ok = polygon_circle_dist(&rot_ha, cand_off, *radius) >= safe_gap
                        && polygon_circle_dist(&rot_hb, cand_off, *radius) >= safe_gap;
                    (ok, Aabb::from_circle(cand_off, *radius))
                }
                Shape::Polygon { .. } => {
                    RigidTransform::around_pivot(g_theta, guest_pivot, cand_off)
                        .apply_into(guest_clean_poly, rg);
                    let bg = Aabb::from_points(rg);
                    if !bg.intersects(box_ab) {
                        (false, bg)
                    } else {
                        let ok = poly_pair_clear(&rot_ha, ca, rg, safe_gap)
                            && poly_pair_clear(&rot_hb, cb, rg, safe_gap);
                        (ok, bg)
                    }
                }
            }
        };

        for &seed_pt in &cand_pts {
            let (mut ok, mut box_g) = fits_at(seed_pt, &mut rot_guest);
            let mut chosen_off = seed_pt;
            if ok {
                // Pull inward toward `center_ab` ONLY while clear, keeping guest nested tightly against notch walls
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    let try_pt = center_ab + (seed_pt - center_ab) * mid;
                    if fits_at(try_pt, &mut rot_guest).0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                chosen_off = center_ab + (seed_pt - center_ab) * hi;
                let (f_ok, f_bg) = fits_at(chosen_off, &mut rot_guest);
                ok = f_ok;
                box_g = f_bg;
            }
            if !ok {
                continue;
            }
            let comb = Aabb {
                min_x: box_ab.min_x.min(box_g.min_x),
                min_y: box_ab.min_y.min(box_g.min_y),
                max_x: box_ab.max_x.max(box_g.max_x),
                max_y: box_ab.max_y.max(box_g.max_y),
            };
            let extra_box = (comb.width() * comb.height() - pair_box_area).max(0.0);
            let guest_box_area = (box_g.width() * box_g.height()).max(guest_area);
            let saved = guest_box_area - extra_box;
            if extra_box <= guest_area * 0.28
                && saved > guest_area * 0.60
                && best.as_ref().is_none_or(|b| saved > b.saved_area)
            {
                best = Some(PocketMateTemplate {
                    host_spec,
                    guest_spec,
                    host_theta: host_pair.base_theta,
                    guest_theta: g_theta,
                    rel_offset: chosen_off,
                    saved_area: saved,
                });
            }
        }
    }
    best
}

/// Discovers a high-density 2-panel super-brick `(spec_a, spec_b)` across distinct peer panels
/// (`0.40 <= area_b / area_a <= 2.50`), unlocking mirror-grade interlocking on chiral left/right
/// garment panels without ever flipping coordinates.
#[allow(clippy::too_many_arguments)]
pub fn discover_peer_panel_pair(
    spec_a: usize,
    poly_a: &[Vec2],
    area_a: f64,
    pivot_a: Vec2,
    angles_a: &[f64],
    spec_b: usize,
    poly_b: &[Vec2],
    area_b: f64,
    pivot_b: Vec2,
    angles_b: &[f64],
    sheet_w: f64,
    continuous_rot: bool,
    safe_gap: f64,
    deadline: Instant,
) -> Option<PeerPairTemplate> {
    if spec_a == spec_b
        || poly_a.len() < 3
        || poly_b.len() < 3
        || angles_a.is_empty()
        || angles_b.is_empty()
        || Instant::now() >= deadline
    {
        return None;
    }
    let ratio = area_b / area_a.max(1.0);
    if !(0.40..=2.50).contains(&ratio) {
        return None;
    }
    let heavy = poly_a.len() + poly_b.len() > 130;

    let mut thetas_a: Vec<f64> = Vec::with_capacity(4);
    thetas_a.push(angles_a[0]);
    if !continuous_rot {
        for &a in angles_a.iter().skip(1).take(3) {
            if !thetas_a.iter().any(|&x| angle_near(x, a, 0.02)) {
                thetas_a.push(a);
            }
        }
    } else if angles_a.len() > 4 {
        thetas_a.push(angles_a[4]);
    }

    let mut thetas_b: Vec<f64> = Vec::with_capacity(14);
    for &b in angles_b.iter().take(if heavy { 4 } else { 6 }) {
        if !thetas_b.iter().any(|&x| angle_near(x, b, 0.015)) {
            thetas_b.push(b);
        }
    }
    if continuous_rot {
        let b0 = angles_b[0];
        let extra_degs: &[f64] = if heavy {
            &[90.0, 180.0, 270.0]
        } else {
            &[90.0, 180.0, 270.0, -4.0, 4.0, 176.0, 184.0]
        };
        for &deg in extra_degs {
            let cand = (b0 + deg.to_radians()).rem_euclid(std::f64::consts::TAU);
            if !thetas_b.iter().any(|&x| angle_near(x, cand, 0.015)) {
                thetas_b.push(cand);
            }
        }
    }

    let mut rot_a = Vec::with_capacity(poly_a.len());
    let mut rot_b0 = Vec::with_capacity(poly_b.len());
    let mut rot_b = Vec::with_capacity(poly_b.len());
    let mut best: Option<(f64, PeerPairTemplate)> = None;

    for &th_a in &thetas_a {
        if Instant::now() >= deadline {
            break;
        }
        RigidTransform::around_pivot(th_a, pivot_a, Vec2::ZERO).apply_into(poly_a, &mut rot_a);
        let box_a = Aabb::from_points(&rot_a);
        let wa = box_a.width().max(1e-3);
        let ha = box_a.height().max(1e-3);
        let fill_a = area_a / (wa * ha);

        let mut chunks_a = [EdgeChunk::default(); MAX_EDGE_CHUNKS];
        let na_c = build_edge_chunks(&rot_a, &mut chunks_a);
        let ca = &chunks_a[..na_c];

        for &th_b in &thetas_b {
            if Instant::now() >= deadline {
                break;
            }
            RigidTransform::around_pivot(th_b, pivot_b, Vec2::ZERO)
                .apply_into(poly_b, &mut rot_b0);
            let box_b0 = Aabb::from_points(&rot_b0);
            let wb = box_b0.width().max(1e-3);
            let hb = box_b0.height().max(1e-3);
            let fill_b = area_b / (wb * hb);
            if fill_a >= 0.85 && fill_b >= 0.85 {
                continue;
            }
            let solo_fill = (area_a + area_b) / (wa * ha + wb * hb);
            let base_align = Vec2::new(
                0.5 * (box_a.min_x + box_a.max_x - box_b0.min_x - box_b0.max_x),
                0.5 * (box_a.min_y + box_a.max_y - box_b0.min_y - box_b0.max_y),
            );

            // 1) Vertical docking (`dy` inward scan + bisection across X-alignment offsets + X snug)
            let max_dy = 0.5 * (ha + hb) + safe_gap + 2.0;
            let min_dy = -0.36 * ha.min(hb);
            let v_fracs: &[f64] = if heavy {
                &[-0.48, -0.24, 0.0, 0.24, 0.48]
            } else {
                &[-0.58, -0.44, -0.30, -0.16, -0.06, 0.0, 0.06, 0.16, 0.30, 0.44, 0.58]
            };
            let span_x = wa.max(wb);
            for &fx in v_fracs {
                for sgn in [1.0_f64, -1.0_f64] {
                    RigidTransform::around_pivot(
                        th_b,
                        pivot_b,
                        base_align + Vec2::new(fx * span_x, sgn * max_dy),
                    )
                    .apply_into(poly_b, &mut rot_b);
                    if !poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                        continue;
                    }
                    let mut last_good = max_dy;
                    let mut first_bad: Option<f64> = None;
                    let scan_steps = if heavy { 12usize } else { 18usize };
                    for step in 1..=scan_steps {
                        let t = (step as f64) / (scan_steps as f64);
                        let d_try = max_dy - t * (max_dy - min_dy);
                        RigidTransform::around_pivot(
                            th_b,
                            pivot_b,
                            base_align + Vec2::new(fx * span_x, sgn * d_try),
                        )
                        .apply_into(poly_b, &mut rot_b);
                        if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                            last_good = d_try;
                        } else {
                            first_bad = Some(d_try);
                            break;
                        }
                    }
                    let mut hi = last_good;
                    if let Some(mut lo) = first_bad {
                        let b_steps = if heavy { 6 } else { 8 };
                        for _ in 0..b_steps {
                            let mid = 0.5 * (lo + hi);
                            let off = base_align + Vec2::new(fx * span_x, sgn * mid);
                            RigidTransform::around_pivot(th_b, pivot_b, off)
                                .apply_into(poly_b, &mut rot_b);
                            if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                    }
                    let mut off = base_align + Vec2::new(fx * span_x, sgn * hi);
                    if fx.abs() > 1e-4 {
                        let ortho = Vec2::new(-fx.signum(), 0.0);
                        let mut og = 0.0_f64;
                        let mut ob = fx.abs() * span_x;
                        for _ in 0..6 {
                            let mid = 0.5 * (og + ob);
                            RigidTransform::around_pivot(th_b, pivot_b, off + ortho * mid)
                                .apply_into(poly_b, &mut rot_b);
                            if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                                og = mid;
                            } else {
                                ob = mid;
                            }
                        }
                        if og > 1e-4 {
                            off = off + ortho * og;
                        }
                    }
                    RigidTransform::around_pivot(th_b, pivot_b, off)
                        .apply_into(poly_b, &mut rot_b);
                    if !poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                        continue;
                    }
                    let box_b = Aabb::from_points(&rot_b);
                    let comb = box_a.union(box_b);
                    let cw = comb.width().max(1e-3);
                    let ch = comb.height().max(1e-3);
                    let fits_w = if continuous_rot {
                        cw.min(ch) <= sheet_w - 1.0
                    } else {
                        ch <= sheet_w - 1.0
                    };
                    if !fits_w {
                        continue;
                    }
                    let comb_fill = (area_a + area_b) / (cw * ch);
                    let gain = comb_fill - solo_fill;
                    let score = comb_fill + 0.35 * gain;
                    if gain >= 0.042
                        && comb_fill >= 0.72
                        && best.as_ref().is_none_or(|(bs, _)| score > *bs)
                    {
                        best = Some((
                            score,
                            PeerPairTemplate {
                                spec_a,
                                spec_b,
                                theta_a: th_a,
                                theta_b: th_b,
                                offset_b: off,
                                comb_w: cw,
                                comb_h: ch,
                                combined_fill: comb_fill,
                                fill_gain: gain,
                            },
                        ));
                    }
                }
            }

            // 2) Horizontal docking (`dx` inward scan + bisection across Y-alignment offsets + Y snug)
            let max_dx = 0.5 * (wa + wb) + safe_gap + 2.0;
            let min_dx = -0.36 * wa.min(wb);
            let h_fracs: &[f64] = if heavy {
                &[-0.44, -0.22, 0.0, 0.22, 0.44]
            } else {
                &[-0.55, -0.38, -0.20, 0.0, 0.20, 0.38, 0.55]
            };
            let span_y = ha.max(hb);
            for &fy in h_fracs {
                for sgn in [1.0_f64, -1.0_f64] {
                    RigidTransform::around_pivot(
                        th_b,
                        pivot_b,
                        base_align + Vec2::new(sgn * max_dx, fy * span_y),
                    )
                    .apply_into(poly_b, &mut rot_b);
                    if !poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                        continue;
                    }
                    let mut last_good = max_dx;
                    let mut first_bad: Option<f64> = None;
                    let scan_steps = if heavy { 12usize } else { 18usize };
                    for step in 1..=scan_steps {
                        let t = (step as f64) / (scan_steps as f64);
                        let d_try = max_dx - t * (max_dx - min_dx);
                        RigidTransform::around_pivot(
                            th_b,
                            pivot_b,
                            base_align + Vec2::new(sgn * d_try, fy * span_y),
                        )
                        .apply_into(poly_b, &mut rot_b);
                        if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                            last_good = d_try;
                        } else {
                            first_bad = Some(d_try);
                            break;
                        }
                    }
                    let mut hi = last_good;
                    if let Some(mut lo) = first_bad {
                        let b_steps = if heavy { 6 } else { 8 };
                        for _ in 0..b_steps {
                            let mid = 0.5 * (lo + hi);
                            let off = base_align + Vec2::new(sgn * mid, fy * span_y);
                            RigidTransform::around_pivot(th_b, pivot_b, off)
                                .apply_into(poly_b, &mut rot_b);
                            if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                    }
                    let mut off = base_align + Vec2::new(sgn * hi, fy * span_y);
                    if fy.abs() > 1e-4 {
                        let ortho = Vec2::new(0.0, -fy.signum());
                        let mut og = 0.0_f64;
                        let mut ob = fy.abs() * span_y;
                        for _ in 0..6 {
                            let mid = 0.5 * (og + ob);
                            RigidTransform::around_pivot(th_b, pivot_b, off + ortho * mid)
                                .apply_into(poly_b, &mut rot_b);
                            if poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                                og = mid;
                            } else {
                                ob = mid;
                            }
                        }
                        if og > 1e-4 {
                            off = off + ortho * og;
                        }
                    }
                    RigidTransform::around_pivot(th_b, pivot_b, off)
                        .apply_into(poly_b, &mut rot_b);
                    if !poly_pair_clear(&rot_a, ca, &rot_b, safe_gap) {
                        continue;
                    }
                    let box_b = Aabb::from_points(&rot_b);
                    let comb = box_a.union(box_b);
                    let cw = comb.width().max(1e-3);
                    let ch = comb.height().max(1e-3);
                    let fits_w = if continuous_rot {
                        cw.min(ch) <= sheet_w - 1.0
                    } else {
                        ch <= sheet_w - 1.0
                    };
                    if !fits_w {
                        continue;
                    }
                    let comb_fill = (area_a + area_b) / (cw * ch);
                    let gain = comb_fill - solo_fill;
                    let score = comb_fill + 0.35 * gain;
                    if gain >= 0.042
                        && comb_fill >= 0.72
                        && best.as_ref().is_none_or(|(bs, _)| score > *bs)
                    {
                        best = Some((
                            score,
                            PeerPairTemplate {
                                spec_a,
                                spec_b,
                                theta_a: th_a,
                                theta_b: th_b,
                                offset_b: off,
                                comb_w: cw,
                                comb_h: ch,
                                combined_fill: comb_fill,
                                fill_gain: gain,
                            },
                        ));
                    }
                }
            }
        }
    }
    best.map(|(_, pp)| pp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::polygon_centroid;

    #[test]
    fn self_pair_docks_tapered_trapezoid_180_and_curved_arc_0_deg() {
        // 1. Tapered trouser leg trapezoid (wide left 200 mm, narrow right 80 mm, length 420 mm)
        let trap = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(420.0, 40.0),
            Vec2::new(420.0, 120.0),
            Vec2::new(0.0, 200.0),
        ];
        let area_t = polygon_area(&trap);
        let piv_t = polygon_centroid(&trap);
        let angs_t = compute_candidate_angles(
            &Shape::Polygon {
                vertices: trap.clone(),
            },
            6000.0,
            1500.0,
            16,
        );
        let sp_t = discover_self_pairs(
            0,
            &trap,
            area_t,
            piv_t,
            &angs_t,
            true,
            1.001,
            Instant::now() + std::time::Duration::from_secs(2),
        )
        .expect("must pair tapered trapezoid");
        let pair_eff_t =
            (2.0 * area_t) / (sp_t.combined_aabb.width() * sp_t.combined_aabb.height());
        assert!(
            pair_eff_t > 0.92,
            "expected > 92% V6 trapezoid pair fill, got {pair_eff_t:.3}"
        );

        // 2. Curved C-arc waistband (360 mm wide, 22 mm thick, 55 mm arch sag) -> 0-deg parallel spoon-stacking!
        let mut arc = Vec::new();
        let n = 24usize;
        for i in 0..=n {
            let t = (i as f64) / (n as f64);
            let x = 360.0 * t;
            let y = 55.0 * (4.0 * t * (1.0 - t));
            arc.push(Vec2::new(x, y));
        }
        for i in (0..=n).rev() {
            let t = (i as f64) / (n as f64);
            let x = 360.0 * t;
            let y = 55.0 * (4.0 * t * (1.0 - t)) + 22.0;
            arc.push(Vec2::new(x, y));
        }
        let area_a = polygon_area(&arc);
        let piv_a = polygon_centroid(&arc);
        let angs_a = compute_candidate_angles(
            &Shape::Polygon {
                vertices: arc.clone(),
            },
            6000.0,
            1500.0,
            16,
        );
        let sp_a = discover_self_pairs(
            1,
            &arc,
            area_a,
            piv_a,
            &angs_a,
            true,
            1.001,
            Instant::now() + std::time::Duration::from_secs(2),
        )
        .expect("must spoon-stack curved arc");
        assert!(
            sp_a.efficiency_gain > 0.12,
            "expected > 12% spoon-stacking gain on curved arc, got {:.3}",
            sp_a.efficiency_gain
        );

        // 3. 3-piece Super-Cluster triad: beveled-corner stepped leg pair docks at >92% fill and leaves a 40x55 corner notch for a 20x20 filler
        let notched_leg = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(380.0, 0.0),
            Vec2::new(420.0, 55.0),
            Vec2::new(420.0, 110.0),
            Vec2::new(180.0, 110.0),
            Vec2::new(180.0, 200.0),
            Vec2::new(0.0, 200.0),
        ];
        let area_nl = polygon_area(&notched_leg);
        let piv_nl = polygon_centroid(&notched_leg);
        let angs_nl = compute_candidate_angles(
            &Shape::Polygon {
                vertices: notched_leg.clone(),
            },
            6000.0,
            1500.0,
            16,
        );
        let sp_nl = discover_self_pairs(
            2,
            &notched_leg,
            area_nl,
            piv_nl,
            &angs_nl,
            true,
            1.001,
            Instant::now() + std::time::Duration::from_secs(2),
        )
        .expect("must pair notched trouser leg");
        let filler = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(20.0, 20.0),
            Vec2::new(0.0, 20.0),
        ];
        let triad = discover_pair_pocket_mate(
            2,
            &notched_leg,
            piv_nl,
            &sp_nl,
            3,
            &Shape::Polygon {
                vertices: filler.clone(),
            },
            &filler,
            20.0 * 20.0,
            polygon_centroid(&filler),
            &[0.0],
            1.001,
            Instant::now() + std::time::Duration::from_secs(2),
        )
        .expect("must tuck small filler into docked trouser-leg corner notch");
        assert!(triad.saved_area > 350.0);
    }

    #[test]
    fn peer_pair_docks_chiral_left_and_right_trouser_legs_without_flipping() {
        // Asymmetric chiral Left Leg (`320 x 300`, `solo_fill ~ 0.617`) plus its mirror Right Leg
        // supplied as a separate piece spec in JSON (matching chiral left/right panels in real sets).
        let left_leg = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(320.0, 0.0),
            Vec2::new(320.0, 114.0),
            Vec2::new(122.0, 122.0),
            Vec2::new(114.0, 300.0),
            Vec2::new(0.0, 300.0),
        ];
        // Mirror around Y = 300 in CCW winding (representing the separate right-leg pattern piece in JSON)
        let mut right_leg: Vec<Vec2> = left_leg
            .iter()
            .map(|v| Vec2::new(v.x, 300.0 - v.y))
            .collect();
        right_leg.reverse();

        let area_l = polygon_area(&left_leg);
        let area_r = polygon_area(&right_leg);
        let piv_l = polygon_centroid(&left_leg);
        let piv_r = polygon_centroid(&right_leg);
        let angs_l = compute_candidate_angles(
            &Shape::Polygon {
                vertices: left_leg.clone(),
            },
            6000.0,
            1500.0,
            16,
        );
        let angs_r = compute_candidate_angles(
            &Shape::Polygon {
                vertices: right_leg.clone(),
            },
            6000.0,
            1500.0,
            16,
        );

        let pp = discover_peer_panel_pair(
            0,
            &left_leg,
            area_l,
            piv_l,
            &angs_l,
            1,
            &right_leg,
            area_r,
            piv_r,
            &angs_r,
            1500.0,
            true,
            1.001,
            Instant::now() + std::time::Duration::from_secs(2),
        )
        .expect("must dock chiral left and right trouser legs via rigid rotation");

        assert!(
            pp.combined_fill > 0.80 && pp.fill_gain > 0.10,
            "expected >80% combined fill and >10% gain on chiral pair, got fill={:.3} gain={:.3}",
            pp.combined_fill,
            pp.fill_gain
        );
    }
}
