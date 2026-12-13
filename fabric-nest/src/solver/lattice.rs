use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::geom::distance::{circle_inside_sheet, polygon_inside_sheet, polygon_polygon_dist};
use crate::geom::{Aabb, RigidTransform, Vec2};
use crate::model::{RotationPolicy, Shape};
use crate::solver::{
    build_instance, chunk_pair_clear_dx, instance_inside_sheet, instances_violate_gap,
    layout_used_max_x, translate_instance, PlacedInstance, PreparedProblem,
};
use crate::spatial::SpatialIndex;

#[derive(Clone, Debug)]
pub struct LatticeCell {
    pub spec_idx: usize,
    /// 1 (single) or 2 (`theta` + `theta + PI`) prototypes normalized so combined AABB min = (0, 0).
    pub members: Vec<PlacedInstance>,
    pub comb_w: f64,
    pub comb_h: f64,
    /// Primary rightward-leaning period (`u.x > 0`, either `u.y == 0` for horizontal rows or sheared for vertical cols).
    pub u: Vec2,
    /// Secondary upward-leaning period (`v.y > 0`, either sheared for horizontal rows or `v.x == 0` for vertical cols).
    pub v: Vec2,
    pub bulk_density: f64,
    pub strip_density: f64,
    pub top_shelf_h: f64,
}

#[inline]
fn angle_allowed(prep: &PreparedProblem, theta: f64) -> bool {
    match &prep.problem.constraints.rotation {
        RotationPolicy::Continuous => true,
        RotationPolicy::AllowedAnglesRad(angs) => angs.iter().any(|&a| {
            let d = (a - theta).abs().rem_euclid(TAU);
            d <= 1e-3 || (TAU - d) <= 1e-3
        }),
    }
}

#[inline]
fn groups_violate(
    a: &[PlacedInstance],
    b: &[PlacedInstance],
    delta_b: Vec2,
    prep: &PreparedProblem,
    safe_gap: f64,
) -> bool {
    for ia in a {
        let exp = ia.aabb.expanded(safe_gap);
        for ib in b {
            let shifted_box = Aabb {
                min_x: ib.aabb.min_x + delta_b.x,
                min_y: ib.aabb.min_y + delta_b.y,
                max_x: ib.aabb.max_x + delta_b.x,
                max_y: ib.aabb.max_y + delta_b.y,
            };
            if !exp.intersects(shifted_box) {
                continue;
            }
            let tb = translate_instance(ib, 0, delta_b);
            if instances_violate_gap(ia, &tb, prep, safe_gap) {
                return true;
            }
        }
    }
    false
}

/// Monotonically slides `group_b` from `hi` down toward `lo` along `dir` to find outer contact + bisection.
fn min_clear_shift(
    group_a: &[PlacedInstance],
    group_b: &[PlacedInstance],
    dir: Vec2,
    lo: f64,
    hi: f64,
    prep: &PreparedProblem,
    safe_gap: f64,
) -> Option<f64> {
    if hi < lo || groups_violate(group_a, group_b, dir * hi, prep, safe_gap) {
        return None;
    }
    const STEPS: usize = 16;
    let mut last_good = hi;
    let mut first_bad = None;
    for k in 1..=STEPS {
        let t = hi - (hi - lo) * (k as f64 / STEPS as f64);
        if groups_violate(group_a, group_b, dir * t, prep, safe_gap) {
            first_bad = Some(t);
            break;
        }
        last_good = t;
    }
    let Some(mut bad) = first_bad else {
        return Some(last_good);
    };
    let mut good = last_good;
    for _ in 0..13 {
        let mid = 0.5 * (bad + good);
        if groups_violate(group_a, group_b, dir * mid, prep, safe_gap) {
            bad = mid;
        } else {
            good = mid;
        }
    }
    Some(good)
}

/// Discounts infinite `strip_density` by the finite-band diagonal overhang `(rows - 1) * |v.x|`:
/// equals `strip_density` identically when `v.x == 0`, while penalizing 30-45 deg diagonal triangle waste on short bands.
#[inline]
fn overhang_adjusted_strip_density(
    cell: &LatticeCell,
    est_copies: usize,
    sheet_w: f64,
    margin: f64,
) -> f64 {
    if cell.u.y.abs() > 1e-9 || cell.v.x.abs() <= 1e-3 {
        return cell.strip_density;
    }
    let n_cop = est_copies.max(4);
    let m = cell.members.len().max(1);
    let avail_h = (sheet_w - 2.0 * margin - cell.comb_h).max(0.0);
    let rows = ((avail_h / cell.v.y.max(1.0)).floor() as usize + 1).max(1);
    let cols = n_cop.div_ceil((m * rows).max(1)).max(1);
    let body_x = ((cols as f64) * cell.u.x).max(1.0);
    let overhang = ((rows.saturating_sub(1)) as f64) * cell.v.x.abs();
    cell.strip_density * (body_x / (body_x + overhang))
}

/// Finite-band X-advance per piece when packing `est_copies` across `[0, W]`:
/// penalizes diagonal overhang triangles `(rows - 1) * |v.x|` and discrete column rounding.
#[inline]
fn finite_band_dx_per_piece(
    cell: &LatticeCell,
    est_copies: usize,
    sheet_w: f64,
    margin: f64,
) -> f64 {
    let n_cop = est_copies.max(2);
    let m = cell.members.len().max(1);
    let avail_h = (sheet_w - 2.0 * margin - cell.comb_h).max(0.0);
    let vy = cell.v.y.max(1.0);
    let rows = ((avail_h / vy).floor() as usize + 1).max(1);
    let per_col = (m * rows).max(1);
    let cols = n_cop.div_ceil(per_col).max(1);
    let overhang = if cell.u.y.abs() <= 1e-9 {
        ((rows.saturating_sub(1)) as f64) * cell.v.x.abs()
    } else {
        0.0
    };
    let tail_pad = (cell.comb_w - cell.u.x).max(0.0);
    ((cols as f64) * cell.u.x + overhang + tail_pad) / (n_cop as f64)
}

fn normalize_cluster(mut members: Vec<PlacedInstance>) -> (Vec<PlacedInstance>, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for m in &members {
        min_x = min_x.min(m.aabb.min_x);
        min_y = min_y.min(m.aabb.min_y);
        max_x = max_x.max(m.aabb.max_x);
        max_y = max_y.max(m.aabb.max_y);
    }
    let shift = Vec2::new(-min_x, -min_y);
    for m in &mut members {
        *m = translate_instance(m, 0, shift);
    }
    (members, (max_x - min_x).max(1e-3), (max_y - min_y).max(1e-3))
}

/// Exact Cramer-window neighbor proof: guarantees EVERY subset of lattice sites has pairwise gap >= `safe_gap`.
fn verify_lattice_basis(
    members: &[PlacedInstance],
    comb_w: f64,
    comb_h: f64,
    u: Vec2,
    v: Vec2,
    prep: &PreparedProblem,
    safe_gap: f64,
) -> bool {
    let det = u.cross(v).abs();
    if !det.is_finite() || det < 1.0 {
        return false;
    }
    if members.len() == 2 && instances_violate_gap(&members[0], &members[1], prep, safe_gap) {
        return false;
    }
    let wx = comb_w + safe_gap + 0.5;
    let wy = comb_h + safe_gap + 0.5;
    let i_max = ((wx * v.y.abs() + wy * v.x.abs()) / det).ceil() as isize + 1;
    let j_max = ((wx * u.y.abs() + wy * u.x.abs()) / det).ceil() as isize + 1;
    if i_max > 32 || j_max > 32 {
        return false;
    }
    for j in 0..=j_max {
        let i_start = if j == 0 { 1 } else { -i_max };
        for i in i_start..=i_max {
            let delta = u * (i as f64) + v * (j as f64);
            if delta.x.abs() > wx || delta.y.abs() > wy {
                continue;
            }
            if groups_violate(members, members, delta, prep, safe_gap) {
                return false;
            }
        }
    }
    true
}

fn eval_strip_metrics(
    members: &[PlacedInstance],
    comb_w: f64,
    u: Vec2,
    v: Vec2,
    member_areas: &[f64],
    sheet_w: f64,
    margin: f64,
) -> (f64, f64) {
    let w_avail = sheet_w - 2.0 * margin;
    if w_avail <= 1.0 || u.x <= 1e-3 || v.y <= 1e-3 {
        return (0.0, sheet_w);
    }
    let overhang_pen = 0.16 * (comb_w - u.x).max(0.0);
    let eff_ux = u.x + overhang_pen;
    if u.y.abs() <= 1e-9 {
        // Horizontal rows (`u = (ux, 0)`): exact per-column area across y-phases
        let mut best_area = 0.0_f64;
        let mut best_top = 0.0_f64;
        let mut phases = [0.0_f64; 10];
        for (p, slot) in phases.iter_mut().enumerate().take(8) {
            *slot = margin + v.y * (p as f64 / 8.0);
        }
        phases[8] = margin - members[0].aabb.min_y + 1e-5;
        let top_m = members
            .iter()
            .map(|m| m.aabb.max_y)
            .fold(0.0_f64, f64::max);
        let est_rows = ((w_avail / v.y).floor() as isize).max(0);
        phases[9] = (sheet_w - margin - 1e-5 - top_m - (est_rows as f64) * v.y).rem_euclid(v.y) + margin;

        let j_hi = ((sheet_w / v.y).ceil() as isize) + 2;
        for &oy in &phases {
            let mut a_sum = 0.0_f64;
            let mut max_y = 0.0_f64;
            for j in -2..=j_hi {
                let dy = oy + (j as f64) * v.y;
                for (mi, m) in members.iter().enumerate() {
                    let y0 = m.aabb.min_y + dy;
                    let y1 = m.aabb.max_y + dy;
                    if y0 >= margin && y1 <= sheet_w - margin {
                        a_sum += member_areas[mi];
                        if y1 > max_y {
                            max_y = y1;
                        }
                    }
                }
            }
            if a_sum > best_area + 1e-6 || ((a_sum - best_area).abs() <= 1e-6 && max_y < best_top) {
                best_area = a_sum;
                best_top = max_y;
            }
        }
        let sd = best_area / (eff_ux * sheet_w);
        let shelf = if best_area > 0.0 {
            (sheet_w - best_top).max(0.0)
        } else {
            sheet_w
        };
        (sd, shelf)
    } else {
        // Vertical columns (`v = (0, vy)`, `u = (ux, uy)`): average over 8 consecutive columns
        let j_hi = ((sheet_w / v.y).ceil() as isize) + 2;
        let mut best_sum = 0.0_f64;
        let mut best_top = 0.0_f64;
        for p in 0..6 {
            let oy0 = margin + v.y * (p as f64 / 6.0);
            let mut sum = 0.0_f64;
            let mut max_y = 0.0_f64;
            for col in 0..8 {
                let oy = (oy0 + (col as f64) * u.y).rem_euclid(v.y);
                for j in -2..=j_hi {
                    let dy = oy + (j as f64) * v.y;
                    for (mi, m) in members.iter().enumerate() {
                        let y0 = m.aabb.min_y + dy;
                        let y1 = m.aabb.max_y + dy;
                        if y0 >= margin && y1 <= sheet_w - margin {
                            sum += member_areas[mi];
                            if y1 > max_y {
                                max_y = y1;
                            }
                        }
                    }
                }
            }
            if sum > best_sum {
                best_sum = sum;
                best_top = max_y;
            }
        }
        let avg_area = best_sum / 8.0;
        let sd = avg_area / (eff_ux * sheet_w);
        (sd, (sheet_w - best_top).max(0.0))
    }
}

fn fit_lattice_cell(
    spec_idx: usize,
    members: Vec<PlacedInstance>,
    comb_w: f64,
    comb_h: f64,
    horizontal_rows: bool,
    prep: &PreparedProblem,
    safe_gap: f64,
) -> Option<LatticeCell> {
    let sheet_l = prep.problem.length;
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    if members
        .iter()
        .all(|m| m.aabb.width() + 2.0 * margin > sheet_l || m.aabb.height() + 2.0 * margin > sheet_w)
    {
        return None;
    }

    let (mut u, mut v) = if horizontal_rows {
        let ux = min_clear_shift(
            &members,
            &members,
            Vec2::new(1.0, 0.0),
            1.0,
            comb_w + safe_gap + 0.6,
            prep,
            safe_gap,
        )?;
        let k_span = (((comb_w + safe_gap) / ux.max(1.0)).ceil() as isize + 1).clamp(2, 12);
        let mut row_obs = Vec::with_capacity(members.len() * (2 * k_span as usize + 1));
        for k in -k_span..=k_span {
            let d = Vec2::new((k as f64) * ux, 0.0);
            for m in &members {
                row_obs.push(translate_instance(m, 0, d));
            }
        }
        let mut best_vy: Option<(f64, f64)> = None;
        let mut shifted = Vec::with_capacity(members.len());
        // Test zero shear (`s = 6 -> vx = 0.0`) FIRST so flat seams win unless shear genuinely shrinks `vy`!
        for s in [6usize, 5, 7, 4, 8, 3, 9, 2, 10, 1, 11, 0] {
            let vx = ux * (s as f64 / 12.0) - 0.5 * ux;
            shifted.clear();
            for m in &members {
                shifted.push(translate_instance(m, 0, Vec2::new(vx, 0.0)));
            }
            if let Some(vy) = min_clear_shift(
                &row_obs,
                &shifted,
                Vec2::new(0.0, 1.0),
                1.0,
                comb_h + safe_gap + 0.6,
                prep,
                safe_gap,
            ) {
                if best_vy.is_none_or(|(_, by)| vy + 0.02 < by) {
                    best_vy = Some((vx, vy));
                }
            }
        }
        let (mut bvx, mut bvy) = best_vy?;
        for delta in [-ux / 24.0, ux / 24.0] {
            let vx = (bvx + delta + 0.5 * ux).rem_euclid(ux) - 0.5 * ux;
            shifted.clear();
            for m in &members {
                shifted.push(translate_instance(m, 0, Vec2::new(vx, 0.0)));
            }
            if let Some(vy) = min_clear_shift(
                &row_obs,
                &shifted,
                Vec2::new(0.0, 1.0),
                1.0,
                bvy + 2.0,
                prep,
                safe_gap,
            ) {
                if vy < bvy {
                    bvx = vx;
                    bvy = vy;
                }
            }
        }
        (Vec2::new(ux, 0.0), Vec2::new(bvx, bvy))
    } else {
        let vy = min_clear_shift(
            &members,
            &members,
            Vec2::new(0.0, 1.0),
            1.0,
            comb_h + safe_gap + 0.6,
            prep,
            safe_gap,
        )?;
        let k_span = (((comb_h + safe_gap) / vy.max(1.0)).ceil() as isize + 1).clamp(2, 12);
        let mut col_obs = Vec::with_capacity(members.len() * (2 * k_span as usize + 1));
        for k in -k_span..=k_span {
            let d = Vec2::new(0.0, (k as f64) * vy);
            for m in &members {
                col_obs.push(translate_instance(m, 0, d));
            }
        }
        let mut best_ux: Option<(f64, f64)> = None;
        let mut shifted = Vec::with_capacity(members.len());
        // Test zero vertical stagger (`s = 6 -> uy = 0.0`) FIRST so flat top shelves are preserved on ties!
        for s in [6usize, 5, 7, 4, 8, 3, 9, 2, 10, 1, 11, 0] {
            let uy = vy * (s as f64 / 12.0) - 0.5 * vy;
            shifted.clear();
            for m in &members {
                shifted.push(translate_instance(m, 0, Vec2::new(0.0, uy)));
            }
            if let Some(ux) = min_clear_shift(
                &col_obs,
                &shifted,
                Vec2::new(1.0, 0.0),
                1.0,
                comb_w + safe_gap + 0.6,
                prep,
                safe_gap,
            ) {
                if best_ux.is_none_or(|(bx, _)| ux + 0.02 < bx) {
                    best_ux = Some((ux, uy));
                }
            }
        }
        let (mut bux, mut buy) = best_ux?;
        for delta in [-vy / 24.0, vy / 24.0] {
            let uy = (buy + delta + 0.5 * vy).rem_euclid(vy) - 0.5 * vy;
            shifted.clear();
            for m in &members {
                shifted.push(translate_instance(m, 0, Vec2::new(0.0, uy)));
            }
            if let Some(ux) = min_clear_shift(
                &col_obs,
                &shifted,
                Vec2::new(1.0, 0.0),
                1.0,
                bux + 2.0,
                prep,
                safe_gap,
            ) {
                if ux < bux {
                    bux = ux;
                    buy = uy;
                }
            }
        }
        (Vec2::new(bux, buy), Vec2::new(0.0, vy))
    };

    if !verify_lattice_basis(&members, comb_w, comb_h, u, v, prep, safe_gap) {
        // Single tiny safety pad retry in case a k = 3 diagonal grazing edge was 0.01 mm shy
        if horizontal_rows {
            u.x += 0.15;
            v.y += 0.35;
        } else {
            u.x += 0.35;
            v.y += 0.15;
        }
        if !verify_lattice_basis(&members, comb_w, comb_h, u, v, prep, safe_gap) {
            return None;
        }
    }

    let det = u.cross(v).abs();
    let member_areas: Vec<f64> = members.iter().map(|m| prep.pieces[m.spec_idx].area).collect();
    let cluster_area: f64 = member_areas.iter().sum();
    let bulk_density = cluster_area / det;
    let (strip_density, top_shelf_h) =
        eval_strip_metrics(&members, comb_w, u, v, &member_areas, sheet_w, margin);
    if strip_density <= 1e-6 {
        return None;
    }

    Some(LatticeCell {
        spec_idx,
        members,
        comb_w,
        comb_h,
        u,
        v,
        bulk_density,
        strip_density,
        top_shelf_h,
    })
}

fn evaluate_angle_cells(
    prep: &PreparedProblem,
    spec_idx: usize,
    theta: f64,
    safe_gap: f64,
    radial_phase: Option<f64>,
    deadline: Instant,
    out: &mut Vec<LatticeCell>,
) {
    if Instant::now() >= deadline {
        return;
    }
    let pp = &prep.pieces[spec_idx];
    let sheet_w = prep.problem.width;
    let p0_raw = build_instance(
        prep,
        spec_idx,
        0,
        RigidTransform::around_pivot(theta, pp.pivot, Vec2::ZERO),
    );
    let (single_m, sw, sh) = normalize_cluster(vec![p0_raw]);

    // 1. Single-piece lattice (horizontal rows + vertical columns)
    if let Some(c) = fit_lattice_cell(spec_idx, single_m.clone(), sw, sh, true, prep, safe_gap) {
        out.push(c);
    }
    if Instant::now() >= deadline {
        return;
    }
    if sh * 2.0 + safe_gap <= sheet_w {
        if let Some(c) = fit_lattice_cell(spec_idx, single_m.clone(), sw, sh, false, prep, safe_gap)
        {
            out.push(c);
        }
    }
    if Instant::now() >= deadline {
        return;
    }

    // 2. Double-piece 180-deg lattice (`theta` + `theta + PI`, pure rotation, never mirrored!)
    // By 180-deg Euclidean symmetry, `ux(p1) == ux(p0)` and `vy(p1) == vy(p0)` identically, so `p1` can nest
    // directly into the valley BETWEEN `p0` and `p0 + ux0` (or `p0 + vy0`) for ZERO extra row/col period!
    let partner_theta = (theta + PI).rem_euclid(TAU);
    if !angle_allowed(prep, partner_theta) {
        return;
    }
    let p1_raw = build_instance(
        prep,
        spec_idx,
        0,
        RigidTransform::around_pivot(partner_theta, pp.pivot, Vec2::ZERO),
    );
    let (p1_vec, w1, h1) = normalize_cluster(vec![p1_raw]);
    let p0 = &single_m[0];
    let p1_base = &p1_vec[0];

    // 2a. Compact flat-seam single-pair docking (tracks both min box-area AND min orthogonal span!)
    let mut best_v_box: Option<(f64, PlacedInstance)> = None;
    let mut best_v_hspan: Option<(f64, PlacedInstance)> = None;
    for i in 0..13 {
        let frac = (i as f64 / 12.0) - 0.5;
        let dx = 0.5 * (sw - w1) + frac * 0.88 * sw;
        let p1_dx = [translate_instance(p1_base, 0, Vec2::new(dx, 0.0))];
        if let Some(dy) = min_clear_shift(
            &single_m,
            &p1_dx,
            Vec2::new(0.0, 1.0),
            -0.82 * h1,
            sh + safe_gap + 0.5,
            prep,
            safe_gap,
        ) {
            let placed_p1 = translate_instance(&p1_dx[0], 0, Vec2::new(0.0, dy));
            let comb = p0.aabb.union(placed_p1.aabb);
            if comb.height() <= sheet_w - 2e-4 {
                let box_area = comb.width() * comb.height();
                let h_span = comb.height();
                if best_v_box.as_ref().is_none_or(|(ba, _)| box_area < *ba) {
                    best_v_box = Some((box_area, placed_p1.clone()));
                }
                if best_v_hspan.as_ref().is_none_or(|(bh, _)| h_span < *bh) {
                    best_v_hspan = Some((h_span, placed_p1));
                }
            }
        }
    }
    let mut brick_v_dx = f64::NAN;
    for cand_opt in [best_v_box, best_v_hspan] {
        if let Some((_, partner)) = cand_opt {
            if brick_v_dx.is_finite() && (partner.aabb.min_x - brick_v_dx).abs() < 4.0 {
                continue;
            }
            brick_v_dx = partner.aabb.min_x;
            let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
            if let Some(c) = fit_lattice_cell(spec_idx, cm.clone(), cw, ch, true, prep, safe_gap) {
                out.push(c);
            }
            if ch <= sheet_w - 2e-4 {
                if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                    out.push(c);
                }
            }
        }
    }

    let mut best_h_box: Option<(f64, PlacedInstance)> = None;
    let mut best_h_wspan: Option<(f64, PlacedInstance)> = None;
    for i in 0..13 {
        let frac = (i as f64 / 12.0) - 0.5;
        let dy = 0.5 * (sh - h1) + frac * 0.88 * sh;
        let p1_dy = [translate_instance(p1_base, 0, Vec2::new(0.0, dy))];
        if let Some(dx) = min_clear_shift(
            &single_m,
            &p1_dy,
            Vec2::new(1.0, 0.0),
            -0.82 * w1,
            sw + safe_gap + 0.5,
            prep,
            safe_gap,
        ) {
            let placed_p1 = translate_instance(&p1_dy[0], 0, Vec2::new(dx, 0.0));
            let comb = p0.aabb.union(placed_p1.aabb);
            if comb.height() <= sheet_w - 2e-4 {
                let box_area = comb.width() * comb.height();
                let w_span = comb.width();
                if best_h_box.as_ref().is_none_or(|(ba, _)| box_area < *ba) {
                    best_h_box = Some((box_area, placed_p1.clone()));
                }
                if best_h_wspan.as_ref().is_none_or(|(bw, _)| w_span < *bw) {
                    best_h_wspan = Some((w_span, placed_p1));
                }
            }
        }
    }
    let mut brick_h_dy = f64::NAN;
    for cand_opt in [best_h_box, best_h_wspan] {
        if let Some((_, partner)) = cand_opt {
            if brick_h_dy.is_finite() && (partner.aabb.min_y - brick_h_dy).abs() < 4.0 {
                continue;
            }
            brick_h_dy = partner.aabb.min_y;
            let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
            if let Some(c) = fit_lattice_cell(spec_idx, cm.clone(), cw, ch, true, prep, safe_gap) {
                out.push(c);
            }
            if ch <= sheet_w - 2e-4 {
                if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                    out.push(c);
                }
            }
        }
    }

    // 2b. Valley-interlocked horizontal rows: drop `p1` onto `[p0 - ux0, p0, p0 + ux0]` across `dx in [-0.5*ux0, 0.5*ux0)`
    // Unlocks extra row in `W = 1500` when tapered crotch/ankle valleys nest deeper than a single brick!
    if let Some(ux0) = min_clear_shift(
        &single_m,
        &single_m,
        Vec2::new(1.0, 0.0),
        1.0,
        sw + safe_gap + 0.6,
        prep,
        safe_gap,
    ) {
        let row3 = [
            translate_instance(p0, 0, Vec2::new(-ux0, 0.0)),
            p0.clone(),
            translate_instance(p0, 0, Vec2::new(ux0, 0.0)),
        ];
        let mut best_valley_v: Option<(f64, PlacedInstance)> = None;
        for i in 0..12 {
            let dx = ux0 * (i as f64 / 12.0) - 0.5 * ux0;
            let p1_dx = [translate_instance(p1_base, 0, Vec2::new(dx, 0.0))];
            if let Some(dy) = min_clear_shift(
                &row3,
                &p1_dx,
                Vec2::new(0.0, 1.0),
                -0.88 * h1,
                sh + safe_gap + 0.5,
                prep,
                safe_gap,
            ) {
                let placed_p1 = translate_instance(&p1_dx[0], 0, Vec2::new(0.0, dy));
                let comb = p0.aabb.union(placed_p1.aabb);
                if comb.height() <= sheet_w - 2e-4 {
                    let h_span = comb.height();
                    if best_valley_v.as_ref().is_none_or(|(bh, _)| h_span < *bh) {
                        best_valley_v = Some((h_span, placed_p1));
                    }
                }
            }
        }
        if let Some((_, partner)) = best_valley_v {
            if !brick_v_dx.is_finite() || (partner.aabb.min_x - brick_v_dx).abs() > 6.0 {
                let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
                if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, true, prep, safe_gap) {
                    out.push(c);
                }
            }
        }
    }

    // 2c. Valley-interlocked vertical columns: slide `p1` horizontally onto `[p0 - vy0, p0, p0 + vy0]`
    // Unlocks tighter column pitch for tall curved/tapered garment panels spanning W = 1500 mm!
    if sh <= sheet_w - 2e-4 {
        if let Some(vy0) = min_clear_shift(
            &single_m,
            &single_m,
            Vec2::new(0.0, 1.0),
            1.0,
            sh + safe_gap + 0.6,
            prep,
            safe_gap,
        ) {
            let col3 = [
                translate_instance(p0, 0, Vec2::new(0.0, -vy0)),
                p0.clone(),
                translate_instance(p0, 0, Vec2::new(0.0, vy0)),
            ];
            let mut best_valley_h: Option<(f64, PlacedInstance)> = None;
            for i in 0..12 {
                let dy = vy0 * (i as f64 / 12.0) - 0.5 * vy0;
                let p1_dy = [translate_instance(p1_base, 0, Vec2::new(0.0, dy))];
                if let Some(dx) = min_clear_shift(
                    &col3,
                    &p1_dy,
                    Vec2::new(1.0, 0.0),
                    -0.88 * w1,
                    sw + safe_gap + 0.5,
                    prep,
                    safe_gap,
                ) {
                    let placed_p1 = translate_instance(&p1_dy[0], 0, Vec2::new(dx, 0.0));
                    let comb = p0.aabb.union(placed_p1.aabb);
                    if comb.height() <= sheet_w - 2e-4 {
                        let w_span = comb.width();
                        if best_valley_h.as_ref().is_none_or(|(bw, _)| w_span < *bw) {
                            best_valley_h = Some((w_span, placed_p1));
                        }
                    }
                }
            }
            if let Some((_, partner)) = best_valley_h {
                let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
                if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                    out.push(c);
                }
            }
        }
    }

    // 2d. Radial-Symmetry Phase-Shifted Interlocking (`theta` + `theta + PI/k`) for even-pointed
    // stars (8-point star -> 22.5 deg) and wavy gears (12 waves -> 15 deg) where 180 deg maps teeth onto teeth.
    if let Some(phase) = radial_phase {
        if Instant::now() < deadline {
            let ph_theta = (theta + phase).rem_euclid(TAU);
            if angle_allowed(prep, ph_theta) {
                let p_ph_raw = build_instance(
                    prep,
                    spec_idx,
                    0,
                    RigidTransform::around_pivot(ph_theta, pp.pivot, Vec2::ZERO),
                );
                let (p_ph_vec, wp, hp) = normalize_cluster(vec![p_ph_raw]);
                let p_ph = &p_ph_vec[0];
                let mut best_ph_v: Option<(f64, PlacedInstance)> = None;
                for i in 0..7 {
                    let frac = (i as f64 / 6.0) - 0.5;
                    let dx = 0.5 * (sw - wp) + frac * 0.65 * sw;
                    let cand = [translate_instance(p_ph, 0, Vec2::new(dx, 0.0))];
                    if let Some(dy) = min_clear_shift(
                        &single_m,
                        &cand,
                        Vec2::new(0.0, 1.0),
                        -0.65 * hp,
                        sh + safe_gap + 0.5,
                        prep,
                        safe_gap,
                    ) {
                        let placed_p = translate_instance(&cand[0], 0, Vec2::new(0.0, dy));
                        let comb = p0.aabb.union(placed_p.aabb);
                        if comb.height() <= sheet_w - 2e-4 {
                            let ba = comb.width() * comb.height();
                            if best_ph_v.as_ref().is_none_or(|(b, _)| ba < *b) {
                                best_ph_v = Some((ba, placed_p));
                            }
                        }
                    }
                }
                if let Some((_, partner)) = best_ph_v {
                    let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
                    if let Some(c) = fit_lattice_cell(spec_idx, cm.clone(), cw, ch, true, prep, safe_gap) {
                        out.push(c);
                    }
                    if ch <= sheet_w * 0.65 && Instant::now() < deadline {
                        if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                            out.push(c);
                        }
                    }
                }
            }
        }
    }
}

/// Detects curved-arc pieces (e.g. curved waistbands / collars):
/// `area / convex_hull_area < 0.72 && hull_aspect > 3.5` (or 0-deg parallel `self_pair` with concave arc aspect).
/// Returns the local chord angle (longest convex-hull diameter direction) in radians.
pub(crate) fn detect_curved_arc_chord(prep: &PreparedProblem, spec_idx: usize) -> Option<f64> {
    let pp = &prep.pieces[spec_idx];
    if pp.clean_poly.len() < 5 {
        return None;
    }
    let hull = crate::geom::offset::convex_hull(&pp.clean_poly);
    if hull.len() < 3 {
        return None;
    }
    let hull_area = crate::geom::polygon_area(&hull);
    if hull_area <= 1.0 {
        return None;
    }
    let solidity = pp.area / hull_area;

    // Longest hull diameter = chord axis
    let mut best_d2 = 0.0_f64;
    let mut chord_vec = Vec2::new(1.0, 0.0);
    for i in 0..hull.len() {
        for j in (i + 1)..hull.len() {
            let d = hull[j] - hull[i];
            let d2 = d.norm_sq();
            if d2 > best_d2 {
                best_d2 = d2;
                chord_vec = d;
            }
        }
    }
    let chord_len = best_d2.sqrt();
    if chord_len <= 1e-3 {
        return None;
    }
    let ux = chord_vec.x / chord_len;
    let uy = chord_vec.y / chord_len;
    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    for &v in &hull {
        let proj = -uy * v.x + ux * v.y;
        min_p = min_p.min(proj);
        max_p = max_p.max(proj);
    }
    let chord_thick = (max_p - min_p).max(1e-3);
    let aspect = chord_len / chord_thick;
    let bbox_fill = pp.area / (chord_len * chord_thick).max(1.0);

    let is_0deg_self_pair = pp.self_pair.as_ref().is_some_and(|sp| {
        let d = (sp.partner_theta - sp.base_theta).abs().rem_euclid(TAU);
        d < 0.14 || (TAU - d) < 0.14
    });

    if (solidity < 0.76 && aspect > 2.4)
        || (bbox_fill < 0.44 && aspect > 2.1 && pp.clean_poly.len() >= 8)
        || (is_0deg_self_pair && solidity < 0.82 && aspect > 2.3)
    {
        Some(chord_vec.y.atan2(chord_vec.x))
    } else {
        None
    }
}

/// Evaluates specialized unidirectional 1-member `(((((((` cells for a curved arc:
/// locks 1 single orientation (never 180°-flipped `()` hollow pairs) with chord vertical along W
/// (`u = (dx_min, 0)`) AND chord horizontal along L (`v = (0, dy_min)` stacked `C` column).
fn evaluate_curved_arc_cells(
    prep: &PreparedProblem,
    spec_idx: usize,
    chord_angle: f64,
    safe_gap: f64,
    deadline: Instant,
) -> Vec<LatticeCell> {
    let pp = &prep.pieces[spec_idx];
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let mut thetas: Vec<f64> = Vec::with_capacity(24);
    let push_ang = |list: &mut Vec<f64>, raw: f64| {
        let t = raw.rem_euclid(TAU);
        if angle_allowed(prep, t)
            && !list.iter().any(|&e| {
                let d = (e - t).abs().rem_euclid(TAU);
                d < 0.008 || (TAU - d) < 0.008
            })
        {
            list.push(t);
        }
    };

    if continuous {
        let theta_v = (FRAC_PI_2 - chord_angle).rem_euclid(TAU);
        let theta_h = (-chord_angle).rem_euclid(TAU);
        for base in [theta_v, theta_v + PI, theta_h, theta_h + PI] {
            for deg in [0.0_f64, -1.8, 1.8, -4.5, 4.5, -8.5, 8.5] {
                push_ang(&mut thetas, base + deg.to_radians());
            }
        }
        if let Some(sp) = &pp.self_pair {
            push_ang(&mut thetas, sp.base_theta);
            push_ang(&mut thetas, sp.base_theta + FRAC_PI_2);
        }
    } else if let RotationPolicy::AllowedAnglesRad(angs) = &prep.problem.constraints.rotation {
        for &a in angs {
            push_ang(&mut thetas, a);
        }
    }

    let mut out = Vec::with_capacity(thetas.len() * 2);
    for theta in thetas {
        if Instant::now() >= deadline {
            break;
        }
        let p0_raw = build_instance(
            prep,
            spec_idx,
            0,
            RigidTransform::around_pivot(theta, pp.pivot, Vec2::ZERO),
        );
        let (single_m, sw, sh) = normalize_cluster(vec![p0_raw]);
        // 1. Horizontal rows (`u = (dx_min, 0)`): vertical chord `(((((((` running along +x
        if let Some(c) = fit_lattice_cell(spec_idx, single_m.clone(), sw, sh, true, prep, safe_gap) {
            out.push(c);
        }
        // 2. Vertical column (`v = (0, dy_min)`): horizontal chord stacked `C` column along +y
        if sh <= prep.problem.width - 2e-4 {
            if let Some(c) = fit_lattice_cell(spec_idx, single_m, sw, sh, false, prep, safe_gap) {
                out.push(c);
            }
        }
    }
    out
}

pub fn best_cells_for_spec(
    prep: &PreparedProblem,
    spec_idx: usize,
    k: usize,
    deadline: Instant,
) -> Vec<LatticeCell> {
    let spec = &prep.problem.pieces[spec_idx];
    if prep.n_max_strict * spec.quantity <= 1 || Instant::now() >= deadline {
        return Vec::new();
    }
    let safe_gap = prep.problem.constraints.gap.max(0.0) + 0.001;
    let pp = &prep.pieces[spec_idx];
    let set_area = prep.problem.set_area().max(1.0);
    let curved_chord = detect_curved_arc_chord(prep, spec_idx);
    let min_gate = if curved_chord.is_some() {
        (set_area * 0.003).min(900.0)
    } else {
        (set_area * 0.015).min(2400.0)
    };
    let max_pa = prep.pieces.iter().map(|p| p.area).fold(0.0_f64, f64::max);
    if max_pa >= min_gate && pp.area * (spec.quantity as f64) < min_gate {
        return Vec::new();
    }
    let is_secondary = max_pa >= min_gate && pp.area * (spec.quantity as f64) < set_area * 0.055;

    // Specialized unidirectional 1-member `(((((((` / stacked-`C` LatticeCell for curved arcs
    if let Some(chord_angle) = curved_chord {
        let mut arc_cells =
            evaluate_curved_arc_cells(prep, spec_idx, chord_angle, safe_gap, deadline);
        if !arc_cells.is_empty() {
            let mut selected = Vec::with_capacity(k);
            // Keep top horizontal-row `(((((((` cells AND top vertical-column stacked-`C` cells
            arc_cells.sort_by(|a, b| b.strip_density.partial_cmp(&a.strip_density).unwrap());
            for want_horiz in [true, false] {
                let mut picked_mode = 0usize;
                for c in &arc_cells {
                    let is_h = c.u.y.abs() <= 1e-9;
                    if is_h != want_horiz {
                        continue;
                    }
                    if !selected.iter().any(|p: &LatticeCell| {
                        (p.u.x - c.u.x).abs() < 2.0 && (p.v.y - c.v.y).abs() < 2.0
                    }) {
                        selected.push(c.clone());
                        picked_mode += 1;
                        if picked_mode >= (k / 2).max(2) || selected.len() >= k {
                            break;
                        }
                    }
                }
            }
            arc_cells.sort_by(|a, b| b.bulk_density.partial_cmp(&a.bulk_density).unwrap());
            for c in &arc_cells {
                if selected.len() >= k {
                    break;
                }
                if !selected.iter().any(|p: &LatticeCell| {
                    (p.u.x - c.u.x).abs() < 2.0 && (p.v.y - c.v.y).abs() < 2.0
                }) {
                    selected.push(c.clone());
                }
            }
            return selected;
        }
    }

    if let Shape::Circle { radius } = &spec.shape {
        let p0 = build_instance(
            prep,
            spec_idx,
            0,
            RigidTransform::around_pivot(0.0, Vec2::ZERO, Vec2::new(*radius, *radius)),
        );
        let (members, cw, ch) = normalize_cluster(vec![p0]);
        let d = 2.0 * (*radius) + safe_gap;
        let h_hex = d * 0.866_025_403_784_438_7;
        let mut bases: Vec<(Vec2, Vec2)> = vec![
            (Vec2::new(d, 0.0), Vec2::new(0.5 * d, h_hex)),
            (Vec2::new(h_hex, 0.5 * d), Vec2::new(0.0, d)),
            (Vec2::new(d, 0.0), Vec2::new(0.0, d)),
        ];
        // Also probe rotated hexagonal lattice orientations (10, 15, 20 deg) so circle strips
        // can capture extra vertical rows across W = 1500 mm.
        for deg in [10.0_f64, 15.0, 20.0] {
            let rad = deg.to_radians();
            let (s, c) = rad.sin_cos();
            let rot = |p: Vec2| Vec2::new(c * p.x - s * p.y, s * p.x + c * p.y);
            let u_r = rot(Vec2::new(d, 0.0));
            let v_r = rot(Vec2::new(0.5 * d, h_hex));
            bases.push((u_r, v_r));
        }
        let mut cells = Vec::new();
        for (u, v) in bases {
            if verify_lattice_basis(&members, cw, ch, u, v, prep, safe_gap) {
                let det = u.cross(v).abs();
                let bulk_density = pp.area / det;
                let (strip_density, top_shelf_h) =
                    eval_strip_metrics(&members, cw, u, v, &[pp.area], prep.problem.width, 1e-4);
                if strip_density > 1e-6 {
                    cells.push(LatticeCell {
                        spec_idx,
                        members: members.clone(),
                        comb_w: cw,
                        comb_h: ch,
                        u,
                        v,
                        bulk_density,
                        strip_density,
                        top_shelf_h,
                    });
                }
            }
        }
        cells.sort_by(|a, b| b.strip_density.partial_cmp(&a.strip_density).unwrap());
        cells.truncate(k);
        return cells;
    }

    // Collect deduplicated candidate angles in [0, PI) under Continuous, or exact allowed angles
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let mut thetas: Vec<f64> = Vec::with_capacity(48);
    let push_theta = |list: &mut Vec<f64>, raw: f64, period: f64, tol: f64| {
        let t = raw.rem_euclid(period);
        if !list.iter().any(|&e| {
            let d = (e - t).abs();
            d <= tol || (period - d) <= tol
        }) {
            list.push(t);
        }
    };

    if continuous {
        if let Some(sp) = &pp.self_pair {
            push_theta(&mut thetas, sp.base_theta, PI, 0.022);
            push_theta(&mut thetas, sp.base_theta + FRAC_PI_2, PI, 0.022);
        }
        for &a in &pp.candidate_angles {
            push_theta(&mut thetas, a, PI, 0.022);
        }
        let grid_steps = if pp.clean_poly.len() > 140 {
            10
        } else if is_secondary {
            14
        } else if pp.clean_poly.len() > 64 {
            22
        } else {
            30
        };
        for s in 0..grid_steps {
            push_theta(&mut thetas, PI * (s as f64 / grid_steps as f64), PI, 0.028);
        }
    } else if let RotationPolicy::AllowedAnglesRad(angs) = &prep.problem.constraints.rotation {
        for &a in angs {
            push_theta(&mut thetas, a, TAU, 0.01);
        }
    }

    let radial_phase = if continuous {
        crate::solver::pair::detect_radial_interlock_phase(&pp.clean_poly, pp.area, pp.pivot)
    } else {
        None
    };

    let mut all_cells = Vec::with_capacity(thetas.len() * 3);
    for &th in &thetas {
        if Instant::now() >= deadline {
            break;
        }
        evaluate_angle_cells(prep, spec_idx, th, safe_gap, radial_phase, deadline, &mut all_cells);
    }

    let est_copies = ((prep.n_max_strict * 4 / 5).max(4)) * spec.quantity.max(1);
    let sheet_w = prep.problem.width;

    // Row-Cliff Angle Snapping + Fine Strip Polish:
    // Targets both top overhang-adjusted strip winners AND cells within 24% of unlocking +1 extra row in W = 1500 mm!
    if continuous && !is_secondary && !all_cells.is_empty() && Instant::now() < deadline {
        all_cells.sort_by(|a, b| {
            overhang_adjusted_strip_density(b, est_copies, sheet_w, 1e-4)
                .partial_cmp(&overhang_adjusted_strip_density(a, est_copies, sheet_w, 1e-4))
                .unwrap()
        });
        let mut refine_seeds: Vec<f64> = Vec::with_capacity(4);
        for c in &all_cells {
            let th0 = c.members[0].tf.theta.rem_euclid(PI);
            if !refine_seeds.iter().any(|&e| (e - th0).abs() < 0.05) {
                refine_seeds.push(th0);
                if refine_seeds.len() >= 2 {
                    break;
                }
            }
        }
        // Also add up to 2 cliff-edge angles close to fitting one additional vertical row
        for c in &all_cells {
            if c.top_shelf_h > 1.0 && (c.v.y - c.top_shelf_h) <= 0.24 * c.v.y {
                let th0 = c.members[0].tf.theta.rem_euclid(PI);
                if !refine_seeds.iter().any(|&e| (e - th0).abs() < 0.04) {
                    refine_seeds.push(th0);
                    if refine_seeds.len() >= 4 {
                        break;
                    }
                }
            }
        }
        for base_th in refine_seeds {
            for deg in [-2.6_f64, -1.6, -0.8, 0.8, 1.6, 2.6] {
                if Instant::now() >= deadline {
                    break;
                }
                let th = (base_th + deg.to_radians()).rem_euclid(PI);
                evaluate_angle_cells(prep, spec_idx, th, safe_gap, radial_phase, deadline, &mut all_cells);
            }
        }
    }

    if all_cells.is_empty() {
        return Vec::new();
    }

    // Select diverse top-K: overhang-adjusted strip_density first (preferring 1-member on ties so dual-lane
    // odd-row splits stay unlocked!), then bulk_density, plus 1 orthogonal (~90-deg) cell reserved for Tail Morphing!
    let is_distinct = |cand: &LatticeCell, picked: &[LatticeCell]| -> bool {
        !picked.iter().any(|p| {
            p.members.len() == cand.members.len()
                && (p.u.x - cand.u.x).abs() < 3.0
                && (p.v.y - cand.v.y).abs() < 3.0
                && (p.comb_w - cand.comb_w).abs() < 8.5
        })
    };

    let mut selected = Vec::with_capacity(k);
    let strip_key = |c: &LatticeCell| -> f64 {
        let horiz_bonus = if c.u.y.abs() <= 1e-9 { 2e-5 } else { 0.0 };
        overhang_adjusted_strip_density(c, est_copies, sheet_w, 1e-4) + horiz_bonus
            - (c.members.len() as f64) * 5e-5
    };
    all_cells.sort_by(|a, b| strip_key(b).total_cmp(&strip_key(a)));
    let strip_quota = ((k * 3) / 5).max(2).min(k);
    for c in &all_cells {
        if selected.len() >= strip_quota {
            break;
        }
        if is_distinct(c, &selected) {
            selected.push(c.clone());
        }
    }

    let bulk_key = |c: &LatticeCell| -> f64 { c.bulk_density - (c.members.len() as f64) * 5e-5 };
    all_cells.sort_by(|a, b| bulk_key(b).total_cmp(&bulk_key(a)));
    let bulk_quota = k.saturating_sub(1).max(strip_quota);
    for c in &all_cells {
        if selected.len() >= bulk_quota {
            break;
        }
        if is_distinct(c, &selected) {
            selected.push(c.clone());
        }
    }

    // Reserve final slot for an orthogonal (~90 deg from primary cell) candidate for 90-deg Tail Morphing
    if let Some(primary) = selected.first() {
        let th_p = primary.members[0].tf.theta;
        if selected.len() < k {
            if let Some(orth) = all_cells.iter().find(|c| {
                let dth = (c.members[0].tf.theta - th_p).sin().abs();
                dth >= 0.70 && is_distinct(c, &selected)
            }) {
                selected.push(orth.clone());
            }
        }
    }
    for c in &all_cells {
        if selected.len() >= k {
            break;
        }
        if is_distinct(c, &selected) {
            selected.push(c.clone());
        }
    }
    selected
}

pub fn compute_all_lattice_cells(
    prep: &PreparedProblem,
    deadline: Instant,
) -> Vec<Vec<LatticeCell>> {
    (0..prep.pieces.len())
        .into_par_iter()
        .map(|spec_idx| best_cells_for_spec(prep, spec_idx, 10, deadline))
        .collect()
}

#[inline]
fn instance_inside_sheet_len(
    inst: &PlacedInstance,
    prep: &PreparedProblem,
    sheet_len: f64,
    margin: f64,
    safe_gap: f64,
) -> bool {
    let w = prep.problem.width;
    let ok_box = match &prep.problem.pieces[inst.spec_idx].shape {
        Shape::Polygon { .. } => {
            inst.aabb.min_x >= margin
                && inst.aabb.min_y >= margin
                && inst.aabb.max_x <= sheet_len - margin
                && inst.aabb.max_y <= w - margin
                && polygon_inside_sheet(&inst.world_poly, sheet_len, w, -margin)
        }
        Shape::Circle { radius } => {
            circle_inside_sheet(inst.world_center, *radius, sheet_len, w, -margin)
        }
    };
    if !ok_box {
        return false;
    }
    for dz in &prep.problem.constraints.defect_zones {
        let d = match &prep.problem.pieces[inst.spec_idx].shape {
            Shape::Polygon { .. } => polygon_polygon_dist(&inst.world_poly, dz),
            Shape::Circle { radius } => {
                crate::geom::distance::polygon_circle_dist(dz, inst.world_center, *radius)
            }
        };
        if d < safe_gap {
            return false;
        }
    }
    true
}

#[inline]
fn clear_against_placed(
    cand: &PlacedInstance,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    prep: &PreparedProblem,
    safe_gap: f64,
) -> bool {
    grid.query(cand.aabb.expanded(safe_gap), usize::MAX, cands);
    for &nid in cands.iter() {
        if instances_violate_gap(cand, &placed[nid], prep, safe_gap) {
            return false;
        }
    }
    true
}

/// Enumerates up to `need` valid sites of `cell` starting from `(ox, oy)` inside `[0, max_sheet_len] x [y_lo, y_hi]`
/// that do not collide with `placed` (earlier bands). Self-clearance within the band is guaranteed by `cell`.
#[allow(clippy::too_many_arguments)]
fn collect_lattice_sites_in_y_window(
    prep: &PreparedProblem,
    cell: &LatticeCell,
    ox: f64,
    oy: f64,
    y_lo: f64,
    y_hi: f64,
    need: usize,
    max_sheet_len: f64,
    margin: f64,
    safe_gap: f64,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    out_sites: &mut Vec<PlacedInstance>,
    deadline: Instant,
) {
    out_sites.clear();
    if y_hi <= y_lo + 1.0 || need == 0 {
        return;
    }
    let y_span = y_hi - y_lo;
    if cell.u.y.abs() <= 1e-9 {
        // Horizontal rows: `u = (ux, 0)`, `v = (vx, vy)`
        let j_min = ((y_lo - cell.comb_h - oy) / cell.v.y).floor() as isize - 1;
        let j_max = ((y_hi - oy) / cell.v.y).ceil() as isize + 1;
        let n_rows = (j_max - j_min + 1).max(1) as usize;
        let stop_cap = need + n_rows * cell.members.len() * 2 + 4;

        let max_steps = ((max_sheet_len + cell.comb_w * 2.0) / cell.u.x).ceil() as isize + 4;
        for step in 0..max_steps {
            if (step & 7) == 0 && Instant::now() >= deadline {
                break;
            }
            let mut any_in_range = false;
            for j in j_min..=j_max {
                let dy = oy + (j as f64) * cell.v.y;
                if dy + cell.comb_h < y_lo || dy > y_hi {
                    continue;
                }
                let i0 = ((-cell.comb_w - ox - (j as f64) * cell.v.x) / cell.u.x).floor() as isize;
                let i = i0 + step;
                let dx = ox + (i as f64) * cell.u.x + (j as f64) * cell.v.x;
                if dx <= max_sheet_len {
                    any_in_range = true;
                }
                if dx + cell.comb_w < margin || dx > max_sheet_len - margin {
                    continue;
                }
                let delta = Vec2::new(dx, dy);
                for m in &cell.members {
                    let bx0 = m.aabb.min_x + dx;
                    let bx1 = m.aabb.max_x + dx;
                    let by0 = m.aabb.min_y + dy;
                    let by1 = m.aabb.max_y + dy;
                    if bx0 < margin
                        || by0 < y_lo
                        || bx1 > max_sheet_len - margin
                        || by1 > y_hi
                    {
                        continue;
                    }
                    let cand = translate_instance(m, 0, delta);
                    if instance_inside_sheet_len(&cand, prep, max_sheet_len, margin, safe_gap)
                        && clear_against_placed(&cand, placed, grid, cands, prep, safe_gap)
                    {
                        out_sites.push(cand);
                    }
                }
            }
            if !any_in_range || out_sites.len() >= stop_cap {
                break;
            }
        }
    } else {
        // Vertical columns: `v = (0, vy)`, `u = (ux, uy)`
        let i_min = ((-cell.comb_w - ox) / cell.u.x).floor() as isize - 1;
        let i_max = ((max_sheet_len - ox) / cell.u.x).ceil() as isize + 1;
        let rows_est = ((y_span / cell.v.y).ceil() as usize).max(1);
        let stop_cap = need + rows_est * cell.members.len() * 2 + 4;

        for (step, i) in (i_min..=i_max).enumerate() {
            if (step & 7) == 0 && Instant::now() >= deadline {
                break;
            }
            let dx = ox + (i as f64) * cell.u.x;
            if dx + cell.comb_w < margin {
                continue;
            }
            if dx > max_sheet_len - margin {
                break;
            }
            let base_y = oy + (i as f64) * cell.u.y;
            let j_min = ((y_lo - cell.comb_h - base_y) / cell.v.y).floor() as isize - 1;
            let j_max = ((y_hi - base_y) / cell.v.y).ceil() as isize + 1;
            for j in j_min..=j_max {
                let dy = base_y + (j as f64) * cell.v.y;
                if dy + cell.comb_h < y_lo || dy > y_hi {
                    continue;
                }
                let delta = Vec2::new(dx, dy);
                for m in &cell.members {
                    if m.aabb.min_x + dx < margin
                        || m.aabb.min_y + dy < y_lo
                        || m.aabb.max_x + dx > max_sheet_len - margin
                        || m.aabb.max_y + dy > y_hi
                    {
                        continue;
                    }
                    let cand = translate_instance(m, 0, delta);
                    if instance_inside_sheet_len(&cand, prep, max_sheet_len, margin, safe_gap)
                        && clear_against_placed(&cand, placed, grid, cands, prep, safe_gap)
                    {
                        out_sites.push(cand);
                    }
                }
            }
            if out_sites.len() >= stop_cap {
                break;
            }
        }
    }

    out_sites.sort_by(|a, b| {
        a.aabb
            .max_x
            .partial_cmp(&b.aabb.max_x)
            .unwrap()
            .then_with(|| a.aabb.min_y.partial_cmp(&b.aabb.min_y).unwrap())
    });
    if out_sites.len() > need {
        out_sites.truncate(need);
    }
}

/// Enumerates up to `need` valid sites of `cell` starting from `(ox, oy)` inside `[0, max_sheet_len] x [0, W]`
/// that do not collide with `placed` (earlier bands). Self-clearance within the band is guaranteed by `cell`.
#[allow(clippy::too_many_arguments)]
fn collect_lattice_sites(
    prep: &PreparedProblem,
    cell: &LatticeCell,
    ox: f64,
    oy: f64,
    need: usize,
    max_sheet_len: f64,
    margin: f64,
    safe_gap: f64,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    out_sites: &mut Vec<PlacedInstance>,
    deadline: Instant,
) {
    collect_lattice_sites_in_y_window(
        prep,
        cell,
        ox,
        oy,
        margin,
        prep.problem.width - margin,
        need,
        max_sheet_len,
        margin,
        safe_gap,
        placed,
        grid,
        cands,
        out_sites,
        deadline,
    );
}

/// Slides a newly poured band rigidly along `-x` until exact `safe_gap` contact with `placed`
/// (and any `extra_obs`, e.g. the unslid sibling body part) or `x = margin`.
#[allow(clippy::too_many_arguments)]
fn slide_band_left(
    prep: &PreparedProblem,
    band: &mut [PlacedInstance],
    placed: &[PlacedInstance],
    extra_obs: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    max_slide: f64,
    margin: f64,
    safe_gap: f64,
    deadline: Instant,
) {
    if band.is_empty() || Instant::now() >= deadline {
        return;
    }
    let min_bx = band
        .iter()
        .map(|b| b.aabb.min_x)
        .fold(f64::INFINITY, f64::min);
    let hi_lim = (min_bx - margin - 1e-6).max(0.0).min(max_slide);
    if hi_lim <= 0.05 {
        return;
    }
    if placed.is_empty()
        && extra_obs.is_empty()
        && prep.problem.constraints.defect_zones.is_empty()
    {
        let shift = Vec2::new(-hi_lim, 0.0);
        for b in band.iter_mut() {
            *b = translate_instance(b, b.set_id, shift);
        }
        return;
    }

    let can_shift = |s: f64, grid: &mut SpatialIndex, cands: &mut Vec<usize>| -> bool {
        let delta = Vec2::new(-s, 0.0);
        for b in band.iter() {
            let moved = translate_instance(b, b.set_id, delta);
            if moved.aabb.min_x < margin
                || !instance_inside_sheet_len(&moved, prep, f64::INFINITY, margin, safe_gap)
                || !clear_against_placed(&moved, placed, grid, cands, prep, safe_gap)
            {
                return false;
            }
            if !extra_obs.is_empty() {
                let exp = moved.aabb.expanded(safe_gap);
                for ob in extra_obs {
                    if exp.intersects(ob.aabb) && instances_violate_gap(&moved, ob, prep, safe_gap)
                    {
                        return false;
                    }
                }
            }
        }
        true
    };

    const STEPS: usize = 10;
    let mut best_s = 0.0_f64;
    let mut bad_s = None;
    for k in 1..=STEPS {
        if Instant::now() >= deadline {
            break;
        }
        let s = hi_lim * (k as f64 / STEPS as f64);
        if can_shift(s, grid, cands) {
            best_s = s;
        } else {
            bad_s = Some(s);
            break;
        }
    }
    if let Some(mut hi) = bad_s {
        let mut lo = best_s;
        for _ in 0..8 {
            if Instant::now() >= deadline {
                break;
            }
            let mid = 0.5 * (lo + hi);
            if can_shift(mid, grid, cands) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        best_s = lo;
    }
    if best_s > 1e-3 {
        let delta = Vec2::new(-best_s, 0.0);
        for b in band.iter_mut() {
            *b = translate_instance(b, b.set_id, delta);
        }
    }
}

/// Slides each horizontal row cluster of `band` independently in `-x` into staircase cavities
/// of `placed` while preserving `safe_gap` against sibling rows of `band`.
#[allow(clippy::too_many_arguments)]
fn slide_rows_into_seam(
    prep: &PreparedProblem,
    band: &mut [PlacedInstance],
    placed: &[PlacedInstance],
    row_pitch_y: f64,
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    max_slide: f64,
    margin: f64,
    safe_gap: f64,
    deadline: Instant,
) {
    if band.len() <= 1 || placed.is_empty() || max_slide <= 1.0 || Instant::now() >= deadline {
        return;
    }
    let pitch = row_pitch_y.max(25.0);
    let base_y = band
        .iter()
        .map(|b| b.aabb.min_y)
        .fold(f64::INFINITY, f64::min);
    let row_ids: Vec<isize> = band
        .iter()
        .map(|b| (((b.aabb.min_y + b.aabb.max_y) * 0.5 - base_y) / pitch).round() as isize)
        .collect();
    let mut unique_rows = row_ids.clone();
    unique_rows.sort_unstable();
    unique_rows.dedup();
    if unique_rows.len() <= 1 || unique_rows.len() > 24 {
        return;
    }

    let mut row_idx_buf = Vec::with_capacity(band.len());
    for &rid in &unique_rows {
        if Instant::now() >= deadline {
            break;
        }
        row_idx_buf.clear();
        let mut min_rx = f64::INFINITY;
        for (idx, &r) in row_ids.iter().enumerate() {
            if r == rid {
                row_idx_buf.push(idx);
                min_rx = min_rx.min(band[idx].aabb.min_x);
            }
        }
        let hi_lim = (min_rx - margin - 1e-6).max(0.0).min(max_slide);
        if hi_lim <= 1.0 {
            continue;
        }

        let can_shift_row = |s: f64,
                             band_ref: &[PlacedInstance],
                             grid: &mut SpatialIndex,
                             cands: &mut Vec<usize>|
         -> bool {
            let delta = Vec2::new(-s, 0.0);
            for &idx in &row_idx_buf {
                let moved = translate_instance(&band_ref[idx], band_ref[idx].set_id, delta);
                if moved.aabb.min_x < margin
                    || !instance_inside_sheet_len(&moved, prep, f64::INFINITY, margin, safe_gap)
                    || !clear_against_placed(&moved, placed, grid, cands, prep, safe_gap)
                {
                    return false;
                }
                let exp = moved.aabb.expanded(safe_gap);
                for (oidx, ob) in band_ref.iter().enumerate() {
                    if row_ids[oidx] == rid {
                        continue;
                    }
                    if exp.intersects(ob.aabb) && instances_violate_gap(&moved, ob, prep, safe_gap)
                    {
                        return false;
                    }
                }
            }
            true
        };

        const RSTEPS: usize = 8;
        let mut best_s = 0.0_f64;
        let mut bad_s = None;
        for k in 1..=RSTEPS {
            let s = hi_lim * (k as f64 / RSTEPS as f64);
            if can_shift_row(s, band, grid, cands) {
                best_s = s;
            } else {
                bad_s = Some(s);
                break;
            }
        }
        if let Some(mut hi) = bad_s {
            let mut lo = best_s;
            for _ in 0..6 {
                let mid = 0.5 * (lo + hi);
                if can_shift_row(mid, band, grid, cands) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            best_s = lo;
        }
        if best_s > 0.5 {
            let delta = Vec2::new(-best_s, 0.0);
            for &idx in &row_idx_buf {
                band[idx] = translate_instance(&band[idx], band[idx].set_id, delta);
            }
        }
    }
}

fn build_tuck_protos_for_spec(
    prep: &PreparedProblem,
    spec_idx: usize,
    max_sheet_len: f64,
) -> Vec<PlacedInstance> {
    let pp = &prep.pieces[spec_idx];
    let w = prep.problem.width;
    let pad = 1e-4 + 5e-4;
    let is_small = pp.area < 7500.0;
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let max_ang = if matches!(prep.problem.pieces[spec_idx].shape, Shape::Circle { .. }) {
        1usize
    } else if is_small {
        8usize
    } else {
        14usize
    };

    let mut angles: Vec<f64> = Vec::with_capacity(max_ang);
    let push_ang = |list: &mut Vec<f64>, raw: f64, cap: usize| {
        if list.len() >= cap {
            return;
        }
        let a = raw.rem_euclid(TAU);
        if angle_allowed(prep, a)
            && !list.iter().any(|&b| {
                let d = (a - b).abs().rem_euclid(TAU);
                d < 0.015 || (TAU - d) < 0.015
            })
        {
            list.push(a);
        }
    };

    if let Some(sp) = &pp.self_pair {
        push_ang(&mut angles, sp.base_theta, max_ang);
        push_ang(&mut angles, sp.partner_theta, max_ang);
        if continuous {
            // Include orthogonal +90 / +270 deg rotations for 90-deg Tail Morphing & top-shelf tucking
            push_ang(&mut angles, sp.base_theta + FRAC_PI_2, max_ang);
            push_ang(&mut angles, sp.base_theta + PI + FRAC_PI_2, max_ang);
        }
    }
    if let Some(&a0) = pp.candidate_angles.first() {
        if continuous {
            push_ang(&mut angles, a0, max_ang);
            push_ang(&mut angles, a0 + FRAC_PI_2, max_ang);
            push_ang(&mut angles, a0 + PI, max_ang);
            push_ang(&mut angles, a0 + PI + FRAC_PI_2, max_ang);
        }
    }
    for &a in &pp.candidate_angles {
        if angles.len() >= max_ang {
            break;
        }
        push_ang(&mut angles, a, max_ang);
    }

    let mut protos = Vec::with_capacity(angles.len());
    for theta in angles {
        let proto = build_instance(
            prep,
            spec_idx,
            0,
            RigidTransform::around_pivot(theta, pp.pivot, Vec2::ZERO),
        );
        if proto.aabb.width() + 2.0 * pad <= max_sheet_len && proto.aabb.height() + 2.0 * pad <= w {
            protos.push(proto);
        }
    }
    protos
}

/// Free-angle leftmost placement across `[start_x0, max_sheet_len] x [0, W]` using prebuilt rotated prototypes.
#[allow(clippy::too_many_arguments)]
fn tuck_piece_leftmost(
    prep: &PreparedProblem,
    protos: &[PlacedInstance],
    set_id: usize,
    start_x0: f64,
    max_sheet_len: f64,
    shelf_ys: &[f64],
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
) -> Option<PlacedInstance> {
    if protos.is_empty() {
        return None;
    }
    let spec_idx = protos[0].spec_idx;
    let is_small = prep.pieces[spec_idx].area < 7500.0;
    let w = prep.problem.width;
    let margin = 1e-4;
    let pad = margin + 5e-4;
    let safe_gap = prep.problem.constraints.gap.max(0.0) + 0.001;

    #[allow(clippy::type_complexity)]
    let mut best_cand: Option<(f64, f64, usize, f64, f64, f64, f64, f64)> = None;

    for (p_idx, proto) in protos.iter().enumerate() {
        let pw = proto.aabb.width();
        let ph = proto.aabb.height();
        let off_x = -proto.aabb.min_x + pad;
        let off_y = -proto.aabb.min_y + pad;
        let max_x0 = (max_sheet_len - pw - 2.0 * pad).max(0.0);
        let max_y0 = (w - ph - 2.0 * pad).max(0.0);

        let y_steps = if is_small { 14usize } else { 20usize };
        let flush_tol = ((max_y0 / (y_steps as f64)) * 0.90).max(48.0);
        let mut cand_ys: Vec<f64> = Vec::with_capacity(y_steps + 14);
        let push_y = |list: &mut Vec<f64>, val: f64, tol: f64| {
            if val >= 0.0 && val <= max_y0 && !list.iter().any(|&e| (e - val).abs() <= tol) {
                list.push(val);
            }
        };
        push_y(&mut cand_ys, 0.0, 0.5);
        push_y(&mut cand_ys, max_y0, 0.5);
        for &sy in shelf_ys {
            push_y(&mut cand_ys, sy + safe_gap - margin + 5e-4, 1.8);
        }
        for yi in 1..y_steps {
            let yg = max_y0 * (yi as f64) / (y_steps as f64);
            push_y(&mut cand_ys, yg, 2.5);
        }

        for &y0 in &cand_ys {
            let cy = y0 + off_y;
            let mut x0 = start_x0.min(max_x0);
            let mut feasible: Option<(f64, f64)> = None;

            for _ in 0..220 {
                if x0 > max_x0 {
                    break;
                }
                if let Some((best_score, _, _, _, _, _, _, _)) = &best_cand {
                    if x0 + pw >= *best_score + 24.0 {
                        break;
                    }
                }
                let cand = translate_instance(proto, set_id, Vec2::new(x0 + off_x, cy));
                if !instance_inside_sheet_len(&cand, prep, max_sheet_len, margin, safe_gap) {
                    break;
                }
                grid.query(cand.aabb.expanded(safe_gap), usize::MAX, cands);
                let mut next_jump_x: Option<f64> = None;
                let mut flush_up: Option<f64> = None;
                let mut flush_dn: Option<f64> = None;
                for &nid in cands.iter() {
                    if instances_violate_gap(&cand, &placed[nid], prep, safe_gap) {
                        let jump = chunk_pair_clear_dx(&cand, &placed[nid], safe_gap) + 0.08;
                        next_jump_x =
                            Some(next_jump_x.map_or(x0 + jump, |cur: f64| cur.max(x0 + jump)));
                        let yu = placed[nid].aabb.max_y + safe_gap - margin + 5e-4;
                        if yu >= 0.0 && yu <= max_y0 && (yu - y0).abs() <= flush_tol {
                            flush_up = Some(yu);
                        }
                        let yd = placed[nid].aabb.min_y - ph - safe_gap - margin - 5e-4;
                        if yd >= 0.0 && yd <= max_y0 && (yd - y0).abs() <= flush_tol {
                            flush_dn = Some(yd);
                        }
                    }
                }
                if let Some(nx) = next_jump_x {
                    for fy in [flush_up, flush_dn].into_iter().flatten() {
                        let fc =
                            translate_instance(proto, set_id, Vec2::new(x0 + off_x, fy + off_y));
                        if instance_inside_sheet_len(&fc, prep, max_sheet_len, margin, safe_gap)
                            && clear_against_placed(&fc, placed, grid, cands, prep, safe_gap)
                        {
                            feasible = Some((x0, fy));
                            break;
                        }
                    }
                    if feasible.is_some() {
                        break;
                    }
                    x0 = nx;
                } else {
                    feasible = Some((x0, y0));
                    break;
                }
            }

            let Some((vx0, vy0)) = feasible else {
                continue;
            };

            // Quick backward -x pocket walk
            let mut hi_x = vx0;
            let mut lo_x = vx0;
            let mut hit = false;
            let mut step = 20.0_f64;
            for _ in 0..4 {
                let tx = (hi_x - step).max(0.0);
                if tx >= hi_x - 1e-4 {
                    break;
                }
                let test = translate_instance(proto, set_id, Vec2::new(tx + off_x, vy0 + off_y));
                if instance_inside_sheet_len(&test, prep, max_sheet_len, margin, safe_gap)
                    && clear_against_placed(&test, placed, grid, cands, prep, safe_gap)
                {
                    hi_x = tx;
                    step *= 2.2;
                } else {
                    lo_x = tx;
                    hit = true;
                    break;
                }
            }
            if hit {
                for _ in 0..4 {
                    let mid = 0.5 * (lo_x + hi_x);
                    let test =
                        translate_instance(proto, set_id, Vec2::new(mid + off_x, vy0 + off_y));
                    if instance_inside_sheet_len(&test, prep, max_sheet_len, margin, safe_gap)
                        && clear_against_placed(&test, placed, grid, cands, prep, safe_gap)
                    {
                        hi_x = mid;
                    } else {
                        lo_x = mid;
                    }
                }
            }

            let score_x = hi_x + pw;
            let wall_dist = vy0.min((max_y0 - vy0).max(0.0));
            if best_cand
                .as_ref()
                .is_none_or(|(bs, bw, _, _, _, _, _, _)| (score_x, wall_dist) < (*bs, *bw))
            {
                best_cand = Some((score_x, wall_dist, p_idx, hi_x, vy0, off_x, off_y, max_y0));
            }
        }
    }

    let (_, _, win_p, mut hi_x, mut cur_y, off_x, off_y, max_y0) = best_cand?;
    let proto = &protos[win_p];
    // Fine settle toward nearest Y wall (top ceiling if in upper shelf, bottom floor otherwise), then -x
    let toward_top = cur_y > 0.65 * max_y0;
    let mut bad_y = if toward_top { max_y0 } else { 0.0 };
    let mut hit_y = false;
    let mut y_step = 18.0_f64;
    for _ in 0..6 {
        let ty = if toward_top {
            (cur_y + y_step).min(max_y0)
        } else {
            (cur_y - y_step).max(0.0)
        };
        if (ty - cur_y).abs() <= 1e-5 {
            break;
        }
        let test = translate_instance(proto, set_id, Vec2::new(hi_x + off_x, ty + off_y));
        if instance_inside_sheet_len(&test, prep, max_sheet_len, margin, safe_gap)
            && clear_against_placed(&test, placed, grid, cands, prep, safe_gap)
        {
            cur_y = ty;
            y_step *= 1.8;
        } else {
            bad_y = ty;
            hit_y = true;
            break;
        }
    }
    if hit_y {
        for _ in 0..5 {
            let mid = 0.5 * (cur_y + bad_y);
            let test = translate_instance(proto, set_id, Vec2::new(hi_x + off_x, mid + off_y));
            if instance_inside_sheet_len(&test, prep, max_sheet_len, margin, safe_gap)
                && clear_against_placed(&test, placed, grid, cands, prep, safe_gap)
            {
                cur_y = mid;
            } else {
                bad_y = mid;
            }
        }
    }

    let mut lo_x = (hi_x - 24.0).max(0.0);
    for _ in 0..5 {
        let mid = 0.5 * (lo_x + hi_x);
        let test = translate_instance(proto, set_id, Vec2::new(mid + off_x, cur_y + off_y));
        if instance_inside_sheet_len(&test, prep, max_sheet_len, margin, safe_gap)
            && clear_against_placed(&test, placed, grid, cands, prep, safe_gap)
        {
            hi_x = mid;
        } else {
            lo_x = mid;
        }
    }

    let final_inst = translate_instance(proto, set_id, Vec2::new(hi_x + off_x, cur_y + off_y));
    if instance_inside_sheet_len(&final_inst, prep, max_sheet_len, margin, safe_gap)
        && clear_against_placed(&final_inst, placed, grid, cands, prep, safe_gap)
    {
        Some(final_inst)
    } else {
        None
    }
}

/// Builds a verified multi-member composite lattice cell from `h_idx` and all recursively
/// pocket-nested guests (`C_OUTER -> C_MID -> CORE`, `U_BIG + C_IN`, `STAR8 + 2*C_FILL`, or L/R pairs)
/// whose quantities are exact integer multiples (`1..=pocket_slots.len()`) of `h_idx`'s quantity.
/// Returns `(best_cell, included_specs)` where each entry in `included_specs` is `(spec_idx, count_per_host)`.
fn build_composite_pocket_lattice_cell(
    prep: &PreparedProblem,
    h_idx: usize,
    consumed: &[bool],
    is_arc_spec: &[bool],
    safe_gap: f64,
) -> Option<(LatticeCell, Vec<(usize, usize)>)> {
    let q_h = prep.problem.pieces[h_idx].quantity.max(1);
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);

    // Find first direct guest to anchor `host_theta`
    let first_pm = (0..prep.pieces.len()).find_map(|g| {
        if consumed[g] || is_arc_spec[g] {
            return None;
        }
        let pm = prep.pieces[g].pocket_mate.as_ref()?;
        if pm.host_spec != h_idx {
            return None;
        }
        let q_g = prep.problem.pieces[g].quantity;
        if q_g < q_h {
            return None;
        }
        let max_s = prep.pieces[g].pocket_slots.len().max(1);
        let mult = (q_g / q_h).min(max_s);
        if mult >= 1 {
            Some(pm.clone())
        } else {
            None
        }
    })?;

    let hp = &prep.pieces[h_idx];
    let host_inst = build_instance(
        prep,
        h_idx,
        0,
        RigidTransform::around_pivot(first_pm.host_theta, hp.pivot, Vec2::ZERO),
    );

    let mut members: Vec<PlacedInstance> = vec![host_inst];
    let mut included_specs: Vec<(usize, usize)> = vec![(h_idx, 1)];
    let mut in_cluster = vec![false; prep.pieces.len()];
    in_cluster[h_idx] = true;

    // BFS over cluster members so multi-level Russian-doll chains (`C_OUTER -> C_MID -> CORE`)
    // and multi-cavity guests (`STAR8 -> 2 * C_FILL`) are assembled into one rigid composite cell.
    let mut cursor = 0usize;
    while cursor < members.len() && members.len() < 12 {
        let parent_spec = members[cursor].spec_idx;
        let parent_center = members[cursor].world_center;
        let parent_theta = members[cursor].tf.theta;
        cursor += 1;

        for g in 0..prep.pieces.len() {
            if consumed[g] || in_cluster[g] || is_arc_spec[g] {
                continue;
            }
            let Some(pm0) = &prep.pieces[g].pocket_mate else {
                continue;
            };
            if pm0.host_spec != parent_spec {
                continue;
            }
            let q_g = prep.problem.pieces[g].quantity;
            if q_g < q_h {
                continue;
            }
            let slots = if !prep.pieces[g].pocket_slots.is_empty() {
                &prep.pieces[g].pocket_slots[..]
            } else {
                std::slice::from_ref(pm0)
            };
            let mult = (q_g / q_h).min(slots.len());
            if mult == 0 {
                continue;
            }

            let gp = &prep.pieces[g];
            let mut staged: Vec<PlacedInstance> = Vec::with_capacity(mult);
            let mut all_ok = true;
            for pm in slots.iter().take(mult) {
                let d_theta = (parent_theta - pm.host_theta).rem_euclid(TAU);
                if !continuous && d_theta > 0.02 && (TAU - d_theta) > 0.02 {
                    all_ok = false;
                    break;
                }
                let (s, c) = d_theta.sin_cos();
                let rot_off = Vec2::new(
                    c * pm.rel_offset.x - s * pm.rel_offset.y,
                    s * pm.rel_offset.x + c * pm.rel_offset.y,
                );
                let g_theta = (pm.guest_theta + d_theta).rem_euclid(TAU);
                if !angle_allowed(prep, g_theta) {
                    all_ok = false;
                    break;
                }
                let g_inst = build_instance(
                    prep,
                    g,
                    0,
                    RigidTransform::around_pivot(g_theta, gp.pivot, parent_center + rot_off),
                );
                let clashes = members
                    .iter()
                    .chain(staged.iter())
                    .any(|m| instances_violate_gap(m, &g_inst, prep, safe_gap));
                if clashes {
                    all_ok = false;
                    break;
                }
                staged.push(g_inst);
            }
            if all_ok && staged.len() == mult {
                in_cluster[g] = true;
                included_specs.push((g, mult));
                members.extend(staged);
            }
        }
    }

    if included_specs.len() < 2 {
        return None;
    }

    let (norm_members, cw, ch) = normalize_cluster(members);
    if ch > prep.problem.width - 2e-4 {
        return None;
    }
    let c_h = fit_lattice_cell(h_idx, norm_members.clone(), cw, ch, true, prep, safe_gap);
    let c_v = if ch <= prep.problem.width * 0.65 {
        fit_lattice_cell(h_idx, norm_members.clone(), cw, ch, false, prep, safe_gap)
    } else {
        None
    };
    let mut best = match (c_h, c_v) {
        (Some(a), Some(b)) => {
            if a.strip_density >= b.strip_density {
                Some(a)
            } else {
                Some(b)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    // 2-Cluster 180-degree docking (e.g. U_BIG+C_IN or HOOK+BLOCK back-to-back / mouth-to-mouth):
    if norm_members.len() <= 4
        && norm_members
            .iter()
            .all(|m| angle_allowed(prep, (m.tf.theta + PI).rem_euclid(TAU)))
    {
        let rot_raw: Vec<PlacedInstance> = norm_members
            .iter()
            .map(|m| {
                let pp = &prep.pieces[m.spec_idx];
                let new_c = Vec2::new(-m.world_center.x, -m.world_center.y);
                let new_th = (m.tf.theta + PI).rem_euclid(TAU);
                build_instance(
                    prep,
                    m.spec_idx,
                    0,
                    RigidTransform::around_pivot(new_th, pp.pivot, new_c),
                )
            })
            .collect();
        let (rot_norm, _, _) = normalize_cluster(rot_raw);
        let sheet_w = prep.problem.width;
        let mut best_pair: Option<(f64, Vec<PlacedInstance>)> = None;
        for step in 0..7 {
            let frac = (step as f64 / 6.0) - 0.5;
            // Vertical docking candidate
            let dx_v = frac * 0.85 * cw;
            let shifted_v: Vec<PlacedInstance> = rot_norm
                .iter()
                .map(|m| translate_instance(m, 0, Vec2::new(dx_v, 0.0)))
                .collect();
            if let Some(dy) = min_clear_shift(
                &norm_members,
                &shifted_v,
                Vec2::new(0.0, 1.0),
                -0.80 * ch,
                ch + safe_gap + 0.5,
                prep,
                safe_gap,
            ) {
                let mut combined = norm_members.clone();
                combined.extend(
                    shifted_v
                        .into_iter()
                        .map(|m| translate_instance(&m, 0, Vec2::new(0.0, dy))),
                );
                let (cm, pcw, pch) = normalize_cluster(combined);
                if pch <= sheet_w - 2e-4 {
                    let box_a = pcw * pch;
                    if best_pair.as_ref().is_none_or(|(ba, _)| box_a < *ba) {
                        best_pair = Some((box_a, cm));
                    }
                }
            }
            // Horizontal docking candidate
            let dy_h = frac * 0.85 * ch;
            let shifted_h: Vec<PlacedInstance> = rot_norm
                .iter()
                .map(|m| translate_instance(m, 0, Vec2::new(0.0, dy_h)))
                .collect();
            if let Some(dx) = min_clear_shift(
                &norm_members,
                &shifted_h,
                Vec2::new(1.0, 0.0),
                -0.80 * cw,
                cw + safe_gap + 0.5,
                prep,
                safe_gap,
            ) {
                let mut combined = norm_members.clone();
                combined.extend(
                    shifted_h
                        .into_iter()
                        .map(|m| translate_instance(&m, 0, Vec2::new(dx, 0.0))),
                );
                let (cm, pcw, pch) = normalize_cluster(combined);
                if pch <= sheet_w - 2e-4 {
                    let box_a = pcw * pch;
                    if best_pair.as_ref().is_none_or(|(ba, _)| box_a < *ba) {
                        best_pair = Some((box_a, cm));
                    }
                }
            }
        }
        if let Some((_, pair_members)) = best_pair {
            let (pm, pcw, pch) = normalize_cluster(pair_members);
            for horiz in [true, false] {
                if !horiz && pch > sheet_w * 0.65 {
                    continue;
                }
                if let Some(cand) = fit_lattice_cell(h_idx, pm.clone(), pcw, pch, horiz, prep, safe_gap) {
                    if best
                        .as_ref()
                        .is_none_or(|b| cand.strip_density > b.strip_density + 1e-5)
                    {
                        best = Some(cand);
                    }
                }
            }
        }
    }

    let best = best?;
    Some((best, included_specs))
}

/// Builds a chiral/complementary `LatticeCell` directly from `prep.peer_pairs` when `spec_idx`
/// pairs cleanly with an unconsumed partner (`q_a == q_b` or `q_partner >= q_self` with `q_partner % q_self == 0`).
fn build_peer_pair_lattice_cell(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    spec_idx: usize,
    consumed: &[bool],
    is_arc_spec: &[bool],
    safe_gap: f64,
) -> Option<(LatticeCell, Vec<(usize, usize)>)> {
    if prep.peer_pairs.is_empty() {
        return None;
    }
    let q_self = prep.problem.pieces[spec_idx].quantity.max(1);
    let sheet_w = prep.problem.width;
    let mut best_cand: Option<(f64, LatticeCell, Vec<(usize, usize)>)> = None;

    for pp_tpl in prep.peer_pairs.iter().take(10) {
        let (other_idx, is_a) = if pp_tpl.spec_a == spec_idx {
            (pp_tpl.spec_b, true)
        } else if pp_tpl.spec_b == spec_idx {
            (pp_tpl.spec_a, false)
        } else {
            continue;
        };
        let _ = is_a;
        if consumed[other_idx] || is_arc_spec[other_idx] {
            continue;
        }
        let q_other = prep.problem.pieces[other_idx].quantity.max(1);
        if q_self != q_other {
            continue;
        }
        let pa = &prep.pieces[pp_tpl.spec_a];
        let pb = &prep.pieces[pp_tpl.spec_b];
        let ia = build_instance(
            prep,
            pp_tpl.spec_a,
            0,
            RigidTransform::around_pivot(pp_tpl.theta_a, pa.pivot, Vec2::ZERO),
        );
        let ib = build_instance(
            prep,
            pp_tpl.spec_b,
            0,
            RigidTransform::around_pivot(pp_tpl.theta_b, pb.pivot, pp_tpl.offset_b),
        );
        if instances_violate_gap(&ia, &ib, prep, safe_gap) {
            continue;
        }
        let solo_a = cells[pp_tpl.spec_a].first().map_or(0.0, |c| c.strip_density);
        let solo_b = cells[pp_tpl.spec_b].first().map_or(0.0, |c| c.strip_density);
        let solo_avg = 0.5 * (solo_a + solo_b);

        let (norm, cw, ch) = normalize_cluster(vec![ia, ib]);
        for horiz in [true, false] {
            if !horiz && ch > sheet_w * 0.65 {
                continue;
            }
            if let Some(cell) = fit_lattice_cell(spec_idx, norm.clone(), cw, ch, horiz, prep, safe_gap) {
                let min_req = if q_self == 1 {
                    solo_avg - 0.025
                } else {
                    solo_avg - 0.008
                };
                if cell.strip_density >= min_req
                    && best_cand
                        .as_ref()
                        .is_none_or(|(bd, _, _)| cell.strip_density > *bd + 1e-5)
                {
                    let specs = vec![(pp_tpl.spec_a, 1), (pp_tpl.spec_b, 1)];
                    best_cand = Some((cell.strip_density, cell, specs));
                }
            }
        }
    }

    best_cand.map(|(_, cell, specs)| (cell, specs))
}

/// Fills the inter-row diamond/hourglass pocket between `{0, u, v, u + v}` of `spec_idx`'s primary
/// `LatticeCell` with an unconsumed small piece `g_idx` (`q_g >= q_h`) for zero extra bounding area!
fn build_interrow_hourglass_cell(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    spec_idx: usize,
    consumed: &[bool],
    is_arc_spec: &[bool],
    safe_gap: f64,
    deadline: Instant,
) -> Option<(LatticeCell, Vec<(usize, usize)>)> {
    let base_cell = cells.get(spec_idx)?.first()?;
    if base_cell.members.len() > 2 {
        return None;
    }
    let q_h = prep.problem.pieces[spec_idx].quantity.max(1);
    let h_area = prep.pieces[spec_idx].area * (base_cell.members.len() as f64);
    let mult_per_cell = base_cell.members.len();
    let sheet_w = prep.problem.width;
    let margin = 1e-4;

    // Collect candidate small guests that fit in the diamond pocket without inflating period (u, v)
    let mut guests: Vec<usize> = (0..prep.pieces.len())
        .filter(|&g| {
            g != spec_idx
                && !consumed[g]
                && !is_arc_spec[g]
                && prep.pieces[g].pocket_mate.is_none()
                && prep.problem.pieces[g].quantity >= q_h * mult_per_cell
                && prep.pieces[g].area >= 350.0
                && prep.pieces[g].area <= h_area * 0.36
                && prep.pieces[g].bounding_radius * 2.0 < base_cell.u.x.max(base_cell.v.y) * 1.15
        })
        .collect();
    guests.sort_by(|&a, &b| prep.pieces[b].area.total_cmp(&prep.pieces[a].area));
    guests.truncate(4);

    for g_idx in guests {
        if Instant::now() >= deadline {
            break;
        }
        let gp = &prep.pieces[g_idx];
        let mut angs: Vec<f64> = gp.candidate_angles.iter().take(4).copied().collect();
        if matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous) {
            for &extra in &[0.0, FRAC_PI_2] {
                if !angs.iter().any(|&a| (a - extra).abs() < 0.05) {
                    angs.push(extra);
                }
            }
        }

        let u = base_cell.u;
        let v = base_cell.v;
        let samples = [
            (u + v) * 0.5,
            u * 0.5 + v * 0.25,
            u * 0.5 + v * 0.75,
            u * 0.25 + v * 0.5,
            u * 0.75 + v * 0.5,
            u * 0.5,
            v * 0.5,
        ];
        for &th in &angs {
            for &pt in &samples {
                let cand_g = build_instance(
                    prep,
                    g_idx,
                    0,
                    RigidTransform::around_pivot(th, gp.pivot, pt),
                );
                let mut clear_ok = true;
                'nbr_chk: for ni in -1..=1isize {
                    for nj in -1..=1isize {
                        let d = u * (ni as f64) + v * (nj as f64);
                        for m in &base_cell.members {
                            let tm = translate_instance(m, 0, d);
                            if instances_violate_gap(&cand_g, &tm, prep, safe_gap) {
                                clear_ok = false;
                                break 'nbr_chk;
                            }
                        }
                    }
                }
                if clear_ok {
                    let mut fused = base_cell.members.clone();
                    fused.push(cand_g);
                    let mut comb_box = fused[0].aabb;
                    for m in &fused[1..] {
                        comb_box = comb_box.union(m.aabb);
                    }
                    let cw = comb_box.width();
                    let ch = comb_box.height();
                    if ch <= sheet_w - 2.0 * margin
                        && verify_lattice_basis(&fused, cw, ch, u, v, prep, safe_gap)
                    {
                        let det = u.cross(v).abs();
                        let areas: Vec<f64> =
                            fused.iter().map(|m| prep.pieces[m.spec_idx].area).collect();
                        let cluster_area: f64 = areas.iter().sum();
                        let bulk_density = cluster_area / det;
                        let (strip_density, top_shelf_h) =
                            eval_strip_metrics(&fused, cw, u, v, &areas, sheet_w, margin);
                        if strip_density > base_cell.strip_density + 1e-4 {
                            let new_cell = LatticeCell {
                                spec_idx,
                                members: fused,
                                comb_w: cw,
                                comb_h: ch,
                                u,
                                v,
                                bulk_density,
                                strip_density,
                                top_shelf_h,
                            };
                            let specs = vec![(spec_idx, mult_per_cell), (g_idx, 1)];
                            return Some((new_cell, specs));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Finds a complementary horizontal lane split `[margin, split_y]` + `[split_y + safe_gap, W - margin]`
/// pairing `spec_a` (bottom lane) with `spec_b` (top lane) to eliminate 150-250 mm lateral waste strips.
/// Returns `Some((cell_a_idx, cell_b_idx, split_y, combined_fill))` if it beats solo fill by >= 4%.
fn find_best_horizontal_lane_split(
    cells_a: &[LatticeCell],
    cells_b: &[LatticeCell],
    w: f64,
    margin: f64,
    safe_gap: f64,
    prefer_alt: usize,
) -> Option<(usize, usize, f64, f64)> {
    let w_avail = w - 2.0 * margin;
    if w_avail <= 10.0 || cells_a.is_empty() || cells_b.is_empty() {
        return None;
    }
    let ref_a = cells_a.iter().find(|c| c.u.y.abs() <= 1e-9).unwrap_or(&cells_a[0]);
    let ref_b = cells_b.iter().find(|c| c.u.y.abs() <= 1e-9).unwrap_or(&cells_b[0]);
    let baseline_dens = 0.5 * (ref_a.strip_density + ref_b.strip_density);
    let max_scan = if prefer_alt >= 12 { 8 } else { 6 };

    let mut cands: Vec<(f64, usize, usize, f64)> = Vec::new();
    for (ia, ca) in cells_a.iter().take(max_scan).enumerate() {
        if ca.u.y.abs() > 1e-9 || ca.v.y <= 1.0 || ca.comb_h >= w_avail - safe_gap - 30.0 {
            continue;
        }
        // Solid area per unit X of 1 row of `ca` (`det = u.x * v.y` since `u.y == 0`)
        let row_solid_h_a = ca.bulk_density * ca.v.y;
        let max_ra = (((w_avail - ca.comb_h) / ca.v.y).floor() as usize + 1).clamp(1, 14);
        for (ib, cb) in cells_b.iter().take(max_scan).enumerate() {
            if cb.u.y.abs() > 1e-9 || cb.v.y <= 1.0 || cb.comb_h >= w_avail - safe_gap - 30.0 {
                continue;
            }
            let row_solid_h_b = cb.bulk_density * cb.v.y;
            for ra in 1..=max_ra {
                let ha = ((ra - 1) as f64) * ca.v.y + ca.comb_h;
                let rem_w = w_avail - ha - safe_gap - 0.5;
                if rem_w < cb.comb_h {
                    break;
                }
                let rb = (((rem_w - cb.comb_h) / cb.v.y).floor() as usize) + 1;
                let hb = ((rb - 1) as f64) * cb.v.y + cb.comb_h;
                let span_fill = (ha + hb) / w_avail;
                let true_dens =
                    ((ra as f64) * row_solid_h_a + (rb as f64) * row_solid_h_b) / w_avail;
                let (min_fill, min_gain) = if prefer_alt >= 12 {
                    if baseline_dens < 0.805 {
                        (0.83, 0.004)
                    } else {
                        (0.85, 0.012)
                    }
                } else {
                    (0.89, 0.028)
                };
                if span_fill >= min_fill && true_dens > baseline_dens + min_gain {
                    let split_y = margin + ha + 0.25;
                    cands.push((true_dens, ia, ib, split_y));
                }
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let pick_cap = if prefer_alt >= 12 { 6 } else { 3 };
    let pick = prefer_alt % cands.len().min(pick_cap);
    let (fill, ia, ib, split_y) = cands[pick];
    Some((ia, ib, split_y, fill))
}

/// Packs `n_sets` complete sets on `[0, max_sheet_len] x [0, W]` using Lattice Site Masking for major types
/// followed by free-angle shelf/pocket/tail tucking for minor types and end-of-band stragglers.
pub fn pack_lattice_for_n(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_sets: usize,
    max_sheet_len: f64,
    variant: usize,
    abort_flag: Option<&AtomicBool>,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if n_sets == 0 || cells.len() != prep.pieces.len() || Instant::now() >= deadline {
        return None;
    }
    if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return None;
    }

    let total_pieces = n_sets * prep.pieces_per_set;
    let set_area = prep.problem.set_area().max(1.0);
    let max_piece_area = prep
        .pieces
        .iter()
        .map(|p| p.area)
        .fold(0.0_f64, f64::max);
    let area_gate = if variant % 3 == 2 {
        (set_area * 0.015).min(2500.0)
    } else {
        (set_area * 0.032).clamp(2400.0, 9000.0)
    };
    let all_small = max_piece_area < area_gate;

    let has_multi_q_major = (0..prep.pieces.len()).any(|s| {
        let q = prep.problem.pieces[s].quantity;
        q >= 2 && !cells[s].is_empty() && prep.pieces[s].area * (q as f64) >= area_gate
    });
    // In 4 of 12 variants (`3, 7, 10, 11`), demote `quantity == 1` panels into free single-piece shelf/tail tuckers
    // so e.g. 150..180 mm tall single yokes/legs glide across the 180..240 mm top shelves above `q >= 2` bands!
    let tuck_q1_panels = has_multi_q_major && (variant % 4 == 3 || variant == 10 || variant == 17);
    let tuck_slender_strips = variant >= 12 && (variant % 4 == 0 || (variant >= 20 && variant % 4 == 2));

    let mut is_arc_spec = vec![false; prep.pieces.len()];
    let mut lattice_specs = Vec::new();
    let mut arc_specs = Vec::new();
    let mut tuck_specs = Vec::new();
    for s in 0..prep.pieces.len() {
        let q = prep.problem.pieces[s].quantity;
        if q == 0 {
            continue;
        }
        let curved = detect_curved_arc_chord(prep, s).is_some();
        is_arc_spec[s] = curved;
        let is_slender_strip = !curved
            && !cells[s].is_empty()
            && cells[s][0].comb_h < 135.0
            && cells[s][0].comb_w > cells[s][0].comb_h * 3.0
            && prep.pieces[s].area * (q as f64) < set_area * 0.055;
        let is_lat = !cells[s].is_empty()
            && n_sets * q >= 3
            && !(tuck_q1_panels && q == 1 && !curved)
            && !(tuck_slender_strips && is_slender_strip)
            && (all_small
                || prep.pieces[s].area * (q as f64) >= area_gate
                || (curved && prep.pieces[s].area * (q as f64) >= set_area * 0.003));
        if is_lat {
            if curved {
                arc_specs.push(s);
            } else {
                lattice_specs.push(s);
            }
        } else {
            tuck_specs.push(s);
        }
    }
    if lattice_specs.is_empty() && arc_specs.is_empty() {
        return None;
    }

    // Order lattice bands: keep variants 0..11 bit-compatible with proven V6 orderings (strict non-regression!),
    // variants 12..19 explore finite-band dx ordering, ceiling-alternation, seam-nesting & 90-deg tail morph,
    // and variants >= 20 cycle all 8 orderings including Seam-Slope Matching (`order_mode == 7`).
    let est_w = prep.problem.width;
    let order_mode = if variant < 12 {
        variant % 6
    } else if variant < 20 {
        (variant - 12) % 7
    } else {
        (variant - 20) % 8
    };
    match order_mode {
        0 | 1 => {
            lattice_specs.sort_by(|&a, &b| {
                let ta = prep.pieces[a].area * (prep.problem.pieces[a].quantity as f64);
                let tb = prep.pieces[b].area * (prep.problem.pieces[b].quantity as f64);
                tb.partial_cmp(&ta).unwrap()
            });
        }
        2 => {
            // Shelf-donor bands (usable 95..420 mm top shelf) first so later bands pour into their top shelves!
            lattice_specs.sort_by(|&a, &b| {
                let sa = cells[a][0].top_shelf_h;
                let sb = cells[b][0].top_shelf_h;
                let da = if (95.0..=420.0).contains(&sa) { 1 } else { 0 };
                let db = if (95.0..=420.0).contains(&sb) { 1 } else { 0 };
                db.cmp(&da).then_with(|| {
                    prep.pieces[b]
                        .area
                        .partial_cmp(&prep.pieces[a].area)
                        .unwrap()
                })
            });
        }
        3 => {
            // Smallest major bands first -> largest panel last so its tail stragglers morph 90 deg at the right edge
            lattice_specs.sort_by(|&a, &b| {
                prep.pieces[a]
                    .area
                    .partial_cmp(&prep.pieces[b].area)
                    .unwrap()
            });
        }
        4 => {
            // Highest strip density first
            lattice_specs.sort_by(|&a, &b| {
                cells[b][0]
                    .strip_density
                    .partial_cmp(&cells[a][0].strip_density)
                    .unwrap()
            });
        }
        6 => {
            // Lowest finite-band waste ratio first (`area / finite_band_dx_per_piece`)
            lattice_specs.sort_by(|&a, &b| {
                let ca = n_sets * prep.problem.pieces[a].quantity.max(1);
                let cb = n_sets * prep.problem.pieces[b].quantity.max(1);
                let eff_a = prep.pieces[a].area
                    / finite_band_dx_per_piece(&cells[a][0], ca, est_w, 1e-4).max(1.0);
                let eff_b = prep.pieces[b].area
                    / finite_band_dx_per_piece(&cells[b][0], cb, est_w, 1e-4).max(1.0);
                eff_b.partial_cmp(&eff_a).unwrap()
            });
        }
        7 => {
            // Seam-Slope Matching chain: pair adjacent bands with matching column tilt `v.x / v.y`
            // so successive bands lock flush without 250-400 mm V-shaped inter-band gaps.
            if lattice_specs.len() > 2 {
                lattice_specs.sort_by(|&a, &b| {
                    let ta = prep.pieces[a].area * (prep.problem.pieces[a].quantity as f64);
                    let tb = prep.pieces[b].area * (prep.problem.pieces[b].quantity as f64);
                    tb.partial_cmp(&ta).unwrap()
                });
                let slope_of = |s: usize| -> f64 {
                    let c = &cells[s][0];
                    if c.u.y.abs() <= 1e-9 && c.v.y > 1.0 {
                        c.v.x / c.v.y
                    } else {
                        0.0
                    }
                };
                let mut chained = Vec::with_capacity(lattice_specs.len());
                let mut used_ch = vec![false; lattice_specs.len()];
                chained.push(lattice_specs[0]);
                used_ch[0] = true;
                let mut cur_slope = slope_of(lattice_specs[0]);
                for _ in 1..lattice_specs.len() {
                    let mut best_i = None;
                    let mut best_cost = f64::INFINITY;
                    for (i, &cand_s) in lattice_specs.iter().enumerate() {
                        if used_ch[i] {
                            continue;
                        }
                        let sl = slope_of(cand_s);
                        let cost = (sl - cur_slope).abs();
                        if cost < best_cost {
                            best_cost = cost;
                            best_i = Some(i);
                        }
                    }
                    if let Some(bi) = best_i {
                        used_ch[bi] = true;
                        let picked = lattice_specs[bi];
                        cur_slope = slope_of(picked);
                        chained.push(picked);
                    }
                }
                lattice_specs = chained;
            }
        }
        _ => {
            // Deterministic hash shuffle for multi-worker diversity
            lattice_specs.sort_by_key(|&s| {
                (s as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((variant as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .rotate_left(17)
            });
        }
    }

    // Always append curved-arc specs at the END of the strip as pure homogeneous `(((((((` / `C`-column bands
    // after main body panels have locked tightly together on the left!
    arc_specs.sort_by(|&a, &b| {
        let ta = prep.pieces[a].area * (prep.problem.pieces[a].quantity as f64);
        let tb = prep.pieces[b].area * (prep.problem.pieces[b].quantity as f64);
        tb.partial_cmp(&ta).unwrap()
    });
    lattice_specs.extend(arc_specs);

    let trim_stragglers = variant % 2 == 1;
    let prefer_bulk_cell = variant == 5 || variant >= 9;
    let safe_gap = prep.problem.constraints.gap.max(0.0) + 0.001;
    let margin = 1e-4;
    let w = prep.problem.width;

    let mut placed: Vec<PlacedInstance> = Vec::with_capacity(total_pieces);
    let mut grid = SpatialIndex::new(max_sheet_len + 200.0, w, 120.0, total_pieces + 8);
    let mut cands = Vec::with_capacity(64);
    let mut deferred_items: Vec<(usize, usize)> = Vec::new();
    let mut shelf_ys: Vec<f64> = Vec::with_capacity(12);
    let mut trial_sites = Vec::new();
    let use_dual_lanes = variant >= 8;
    let use_hetero_pairs = variant >= 6 && variant.is_multiple_of(2);
    if use_hetero_pairs {
        // Ensure pocket hosts appear before their nested guests (e.g. U-frame before solid rect insert)
        let mut depth = vec![0usize; prep.pieces.len()];
        for (s, slot) in depth.iter_mut().enumerate() {
            let mut d = 0usize;
            let mut cur = s;
            while let Some(pm) = &prep.pieces[cur].pocket_mate {
                d += 1;
                cur = pm.host_spec;
                if d > prep.pieces.len() {
                    break;
                }
            }
            *slot = d;
        }
        lattice_specs.sort_by_key(|&s| depth[s]);
    }
    let mut consumed = vec![false; prep.pieces.len()];
    let mut body_ceiling_y = w - margin;

    // Selvedge Corridor Runner (variants >= 20, variant % 4 == 2):
    // Reserve a clean continuous top strip along Y -> W for slender waistbands/straps (`<= 85 mm` tall)
    // so major body panels align flush underneath without leaving dead 60-110 mm top ribbons!
    if variant >= 20 && variant % 4 == 2 && !tuck_specs.is_empty() {
        let mut corridor_specs: Vec<usize> = Vec::new();
        let mut cand_protos: Vec<(usize, PlacedInstance)> = Vec::new();
        for &sp in &tuck_specs {
            if matches!(prep.problem.pieces[sp].shape, Shape::Circle { .. }) {
                continue;
            }
            let pp = &prep.pieces[sp];
            let mut best_flat: Option<(f64, PlacedInstance)> = None;
            for &th in pp.candidate_angles.iter().take(8) {
                let raw = build_instance(
                    prep,
                    sp,
                    0,
                    RigidTransform::around_pivot(th, pp.pivot, Vec2::ZERO),
                );
                let (mut norm, cw, ch) = normalize_cluster(vec![raw]);
                if ch <= 82.0 && cw >= ch * 2.2 && cw <= max_sheet_len * 0.45 {
                    if best_flat.as_ref().is_none_or(|(bh, _)| ch < *bh) {
                        best_flat = Some((ch, norm.swap_remove(0)));
                    }
                }
            }
            if let Some((_, inst)) = best_flat {
                corridor_specs.push(sp);
                cand_protos.push((sp, inst));
            }
        }
        if !corridor_specs.is_empty() {
            let max_ch = cand_protos
                .iter()
                .map(|(_, p)| p.aabb.height())
                .fold(0.0_f64, f64::max);
            let total_run_w: f64 = cand_protos
                .iter()
                .map(|(sp, p)| {
                    (p.aabb.width() + safe_gap) * ((n_sets * prep.problem.pieces[*sp].quantity) as f64)
                })
                .sum();
            let need_rows = if total_run_w <= max_sheet_len - 2.0 * margin {
                1usize
            } else if total_run_w <= 2.0 * (max_sheet_len - 2.0 * margin) && max_ch * 2.0 + safe_gap <= 145.0 {
                2usize
            } else {
                0usize
            };
            if need_rows > 0 {
                let mut corr_insts: Vec<PlacedInstance> = Vec::new();
                let mut row_idx = 0usize;
                let mut cur_x = margin + 1e-4;
                let mut ok_corr = true;
                let mut cur_y_top = w - margin - 1e-4;
                'corr_outer: for (sp, proto) in &cand_protos {
                    let q_sp = prep.problem.pieces[*sp].quantity.max(1);
                    let cnt = n_sets * q_sp;
                    let ph = proto.aabb.height();
                    let pw = proto.aabb.width();
                    for copy_idx in 0..cnt {
                        if cur_x + pw > max_sheet_len - margin {
                            row_idx += 1;
                            if row_idx >= need_rows {
                                ok_corr = false;
                                break 'corr_outer;
                            }
                            cur_x = margin + 1e-4;
                            cur_y_top -= max_ch + safe_gap;
                        }
                        let mut inst = translate_instance(
                            proto,
                            (copy_idx / q_sp) + 1,
                            Vec2::new(cur_x, cur_y_top - ph),
                        );
                        if !instance_inside_sheet_len(&inst, prep, max_sheet_len, margin, safe_gap) {
                            ok_corr = false;
                            break 'corr_outer;
                        }
                        cur_x = inst.aabb.max_x + safe_gap;
                        inst.set_id = (copy_idx / q_sp) + 1;
                        corr_insts.push(inst);
                    }
                }
                if ok_corr && !corr_insts.is_empty() {
                    let min_corr_y = corr_insts
                        .iter()
                        .map(|i| i.aabb.min_y)
                        .fold(w - margin, f64::min);
                    if min_corr_y > w - 155.0 {
                        for inst in corr_insts {
                            let id = placed.len();
                            grid.upsert(id, inst.aabb);
                            placed.push(inst);
                        }
                        for sp in &corridor_specs {
                            consumed[*sp] = true;
                        }
                        tuck_specs.retain(|sp| !consumed[*sp]);
                        body_ceiling_y = (min_corr_y - safe_gap).min(w - margin);
                    }
                }
            }
        }
    }

    for (band_pos, &spec_idx) in lattice_specs.iter().enumerate() {
        if consumed[spec_idx] {
            continue;
        }
        if Instant::now() >= deadline
            || abort_flag.is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return None;
        }
        let q = prep.problem.pieces[spec_idx].quantity;
        let need = n_sets * q;
        let prev_max_x = layout_used_max_x(&placed);

        // Option A (variants 12, 14, 16..): Composite Pocket / PeerPair / Inter-Row Hourglass / L-R Hetero Band
        if use_hetero_pairs && !is_arc_spec[spec_idx] {
            let hetero_cand = build_composite_pocket_lattice_cell(
                prep,
                spec_idx,
                &consumed,
                &is_arc_spec,
                safe_gap,
            )
            .or_else(|| {
                if variant >= 20 {
                    build_peer_pair_lattice_cell(
                        prep,
                        cells,
                        spec_idx,
                        &consumed,
                        &is_arc_spec,
                        safe_gap,
                    )
                } else {
                    None
                }
            })
            .or_else(|| {
                if variant >= 20 {
                    build_interrow_hourglass_cell(
                        prep,
                        cells,
                        spec_idx,
                        &consumed,
                        &is_arc_spec,
                        safe_gap,
                        deadline,
                    )
                } else {
                    None
                }
            });
            if let Some((hcell, included_specs)) = hetero_cand {
                let anchor_mult = included_specs
                    .first()
                    .map_or(1, |&(_, m)| m.max(1));
                let cell_copies = (n_sets * q).div_ceil(anchor_mult);
                let total_need = hcell.members.len() * cell_copies;
                let ox = if prev_max_x > 1.0 {
                    (prev_max_x + safe_gap + 0.5).rem_euclid(hcell.u.x.max(1.0))
                } else {
                    margin
                };
                collect_lattice_sites(
                    prep,
                    &hcell,
                    ox,
                    margin + 1e-5,
                    total_need,
                    max_sheet_len,
                    margin,
                    safe_gap,
                    &placed,
                    &mut grid,
                    &mut cands,
                    &mut trial_sites,
                    deadline,
                );
                let mut counts = vec![0usize; prep.pieces.len()];
                let mut h_band = Vec::with_capacity(trial_sites.len());
                for inst in trial_sites.drain(..) {
                    let sp = inst.spec_idx;
                    let sp_need = n_sets * prep.problem.pieces[sp].quantity;
                    if counts[sp] < sp_need {
                        counts[sp] += 1;
                        h_band.push(inst);
                    }
                }
                let cell_expected = (n_sets * q).div_ceil(anchor_mult);
                let all_ok = included_specs.iter().all(|&(sp, mult)| {
                    let expected =
                        (cell_expected * mult).min(n_sets * prep.problem.pieces[sp].quantity);
                    let max_def = (expected / 4).clamp(1, 6);
                    counts[sp] + max_def >= expected
                });
                if all_ok {
                    slide_band_left(
                        prep,
                        &mut h_band,
                        &placed,
                        &[],
                        &mut grid,
                        &mut cands,
                        hcell.u.x * 1.25,
                        margin,
                        safe_gap,
                        deadline,
                    );
                    let mut cur = vec![0usize; prep.pieces.len()];
                    let mut band_top_y = 0.0_f64;
                    for mut inst in h_band {
                        let sp = inst.spec_idx;
                        let q_sp = prep.problem.pieces[sp].quantity.max(1);
                        inst.set_id = (cur[sp] / q_sp) + 1;
                        cur[sp] += 1;
                        band_top_y = band_top_y.max(inst.aabb.max_y);
                        let id = placed.len();
                        grid.upsert(id, inst.aabb);
                        placed.push(inst);
                    }
                    if band_top_y > 50.0 && band_top_y < w - 35.0 {
                        shelf_ys.push(band_top_y);
                    }
                    for &(sp, _) in &included_specs {
                        let q_sp = prep.problem.pieces[sp].quantity.max(1);
                        let sp_need = n_sets * q_sp;
                        for copy_idx in cur[sp]..sp_need {
                            deferred_items.push((sp, (copy_idx / q_sp) + 1));
                        }
                        consumed[sp] = true;
                    }
                    continue;
                }
            }
        }

        // Option B (variants 12..17): Diversified Horizontal Dual-Lane Partitioning (`W = 1500 mm`)
        // Pairs `spec_idx` (bottom lane) with a complementary remaining spec (top lane) to close 150-250 mm lateral waste strips!
        if use_dual_lanes && !is_arc_spec[spec_idx] {
            let mut best_partner: Option<(f64, usize, usize, usize, f64)> = None;
            for &other in lattice_specs.iter().skip(band_pos + 1) {
                if consumed[other] || is_arc_spec[other] || cells[other].is_empty() {
                    continue;
                }
                if let Some((ia, ib, split_y, fill)) = find_best_horizontal_lane_split(
                    &cells[spec_idx],
                    &cells[other],
                    body_ceiling_y + margin,
                    margin,
                    safe_gap,
                    variant.saturating_sub(8),
                ) {
                    if best_partner.as_ref().is_none_or(|(bf, _, _, _, _)| fill > *bf) {
                        best_partner = Some((fill, other, ia, ib, split_y));
                    }
                }
            }
            if let Some((_, other_spec, ia, ib, split_y)) = best_partner {
                let cell_a = &cells[spec_idx][ia];
                let cell_b = &cells[other_spec][ib];
                let q_b = prep.problem.pieces[other_spec].quantity;
                let need_b = n_sets * q_b;
                let ox_a = if prev_max_x > 1.0 {
                    (prev_max_x + safe_gap + 0.5).rem_euclid(cell_a.u.x.max(1.0))
                } else {
                    margin
                };
                let ox_b = if prev_max_x > 1.0 {
                    (prev_max_x + safe_gap + 0.5).rem_euclid(cell_b.u.x.max(1.0))
                } else {
                    margin
                };

                let mut lane_a = Vec::new();
                collect_lattice_sites_in_y_window(
                    prep,
                    cell_a,
                    ox_a,
                    margin + 1e-5,
                    margin,
                    split_y,
                    need,
                    max_sheet_len,
                    margin,
                    safe_gap,
                    &placed,
                    &mut grid,
                    &mut cands,
                    &mut lane_a,
                    deadline,
                );
                let mut lane_b = Vec::new();
                collect_lattice_sites_in_y_window(
                    prep,
                    cell_b,
                    ox_b,
                    split_y + safe_gap + 1e-4,
                    split_y + safe_gap,
                    body_ceiling_y,
                    need_b,
                    max_sheet_len,
                    margin,
                    safe_gap,
                    &placed,
                    &mut grid,
                    &mut cands,
                    &mut lane_b,
                    deadline,
                );

                // If both lanes made meaningful progress, commit them (sliding each lane flush left)
                // and let any remaining copies of the longer spec spill into full width `[margin, W - margin]`!
                if !lane_a.is_empty() && !lane_b.is_empty() {
                    slide_band_left(
                        prep,
                        &mut lane_a,
                        &placed,
                        &lane_b,
                        &mut grid,
                        &mut cands,
                        cell_a.u.x * 1.25,
                        margin,
                        safe_gap,
                        deadline,
                    );
                    let mut cur_a = 0usize;
                    for mut inst in lane_a {
                        inst.set_id = (cur_a / q) + 1;
                        cur_a += 1;
                        let id = placed.len();
                        grid.upsert(id, inst.aabb);
                        placed.push(inst);
                    }
                    slide_band_left(
                        prep,
                        &mut lane_b,
                        &placed,
                        &[],
                        &mut grid,
                        &mut cands,
                        cell_b.u.x * 1.25,
                        margin,
                        safe_gap,
                        deadline,
                    );
                    let mut cur_b = 0usize;
                    for mut inst in lane_b {
                        inst.set_id = (cur_b / q_b) + 1;
                        cur_b += 1;
                        let id = placed.len();
                        grid.upsert(id, inst.aabb);
                        placed.push(inst);
                    }
                    // Spill remaining copies of spec_a or other_spec into full-width `[0, W]` after the dual-lane zone
                    for (sp_rem, q_rem, cur_cnt, need_rem) in [
                        (spec_idx, q, cur_a, need),
                        (other_spec, q_b, cur_b, need_b),
                    ] {
                        if cur_cnt < need_rem {
                            let rem_need = need_rem - cur_cnt;
                            let cell_r = &cells[sp_rem][0];
                            let cur_mx = layout_used_max_x(&placed);
                            let ox_r = (cur_mx + safe_gap + 0.5).rem_euclid(cell_r.u.x.max(1.0));
                            collect_lattice_sites(
                                prep,
                                cell_r,
                                ox_r,
                                margin + 1e-5,
                                rem_need,
                                max_sheet_len,
                                margin,
                                safe_gap,
                                &placed,
                                &mut grid,
                                &mut cands,
                                &mut trial_sites,
                                deadline,
                            );
                            let mut spill = std::mem::take(&mut trial_sites);
                            slide_band_left(
                                prep,
                                &mut spill,
                                &placed,
                                &[],
                                &mut grid,
                                &mut cands,
                                cell_r.u.x * 1.25,
                                margin,
                                safe_gap,
                                deadline,
                            );
                            let mut c_idx = cur_cnt;
                            for mut inst in spill {
                                inst.set_id = (c_idx / q_rem) + 1;
                                c_idx += 1;
                                let id = placed.len();
                                grid.upsert(id, inst.aabb);
                                placed.push(inst);
                            }
                            for copy_idx in c_idx..need_rem {
                                deferred_items.push((sp_rem, (copy_idx / q_rem) + 1));
                            }
                        }
                    }
                    consumed[spec_idx] = true;
                    consumed[other_spec] = true;
                    continue;
                }
            }
        }

        consumed[spec_idx] = true;
        let mut best_band: Option<(f64, usize, Vec<PlacedInstance>, f64, f64, f64)> = None;

        let max_cells_try = cells[spec_idx].len().min(if total_pieces > 550 { 2 } else { 3 });
        let prefer_ceiling = variant >= 12 && ((band_pos + variant) % 2 == 1);
        let n_cells = cells[spec_idx].len();
        for ci in 0..max_cells_try {
            let pick_idx = if variant < 12 {
                if prefer_bulk_cell && n_cells > 1 {
                    (n_cells - 1 - ci) % n_cells
                } else {
                    ci
                }
            } else if variant < 20 {
                if variant % 2 == 1 && n_cells > 1 {
                    (n_cells - 1 - ci) % n_cells
                } else {
                    match ci {
                        0 => 0,
                        1 if n_cells > 1 => n_cells - 1,
                        _ => (1 + variant + band_pos) % n_cells,
                    }
                }
            } else if variant.is_multiple_of(3) {
                match ci {
                    0 => n_cells - 1,
                    1 if n_cells > 1 => n_cells - 2,
                    _ => 0,
                }
            } else if variant % 3 == 1 {
                match ci {
                    0 => 0,
                    1 if n_cells > 1 => 1,
                    _ => n_cells - 1,
                }
            } else {
                (ci + variant + band_pos) % n_cells
            };
            let cell = &cells[spec_idx][pick_idx];
            let ux = cell.u.x.max(1.0);
            let vy = cell.v.y.max(1.0);
            let cell_theta = cell.members[0].tf.theta;

            let seam_ox = if prev_max_x > 1.0 {
                (prev_max_x + safe_gap + 0.5).rem_euclid(ux)
            } else {
                margin
            };
            let x_phases = [
                seam_ox,
                (seam_ox + 0.33 * ux).rem_euclid(ux),
                (seam_ox + 0.67 * ux).rem_euclid(ux),
            ];
            let top_m = cell
                .members
                .iter()
                .map(|m| m.aabb.max_y)
                .fold(0.0_f64, f64::max);
            let eff_span = (body_ceiling_y - margin).max(1.0);
            let est_rows = ((eff_span / vy).floor() as isize).max(0);
            let top_oy =
                (body_ceiling_y - 1e-5 - top_m - (est_rows as f64) * vy).rem_euclid(vy) + margin;
            // Alternate floor (`y = 0`) vs ceiling (`y = W`) alignment across bands so vertical remainder
            // ribbons don't accumulate 100% along `y = 1400..1500 mm`!
            let y_phases = if prefer_ceiling {
                [
                    top_oy,
                    margin + 1e-5,
                    margin + 0.35 * vy,
                    margin + 0.70 * vy,
                ]
            } else {
                [
                    margin + 1e-5,
                    top_oy,
                    margin + 0.35 * vy,
                    margin + 0.70 * vy,
                ]
            };

            let n_xp = if ux < 90.0 { 2 } else { 3 };
            let n_yp = if vy < 90.0 { 2 } else { 4 };
            for &ox in &x_phases[..n_xp] {
                for &oy in &y_phases[..n_yp] {
                    collect_lattice_sites(
                        prep,
                        cell,
                        ox,
                        oy,
                        need,
                        max_sheet_len,
                        margin,
                        safe_gap,
                        &placed,
                        &mut grid,
                        &mut cands,
                        &mut trial_sites,
                        deadline,
                    );
                    if trial_sites.is_empty() {
                        continue;
                    }
                    let got = trial_sites.len();
                    let max_defer = (need / 4).clamp(1, 7);
                    if got + max_defer < need {
                        continue;
                    }
                    let end_x = trial_sites.last().unwrap().aabb.max_x;
                    let better = match &best_band {
                        None => true,
                        Some((b_end, b_got, _, _, _, _)) => {
                            got > *b_got || (got == *b_got && end_x + 0.5 < *b_end)
                        }
                    };
                    if better {
                        best_band = Some((end_x, got, trial_sites.clone(), ux, vy, cell_theta));
                    }
                }
            }
        }

        let (_, _, mut band_insts, band_ux, band_vy, band_theta) = best_band.take()?;
        let orig_full_len = band_insts.len();

        // Partial-column straggler trim + 90-deg Tail Morphing trigger:
        // Eliminates whole-column X jumps caused by remainder pieces at the end of a band.
        // In Wave-2/3 odd variants (`variant >= 20 && variant % 2 == 1`), aggressively trim up to
        // half a column so small-n multi-type sets merge partial columns densely via `tuck_piece_leftmost`!
        let trim_all_cols = variant % 3 == 1 || variant >= 14;
        let aggressive_trim = variant >= 20 && variant % 2 == 1;
        if (trim_stragglers || trim_all_cols) && band_insts.len() == need && need >= 4 {
            let max_r = if aggressive_trim {
                (need / 2).clamp(2, 9).min(need - 1)
            } else if trim_all_cols {
                (need / 4).clamp(2, 7).min(need - 2)
            } else {
                3usize.min(need - 2)
            };
            let jump_thresh = if aggressive_trim {
                (0.34 * band_ux).max(95.0)
            } else if trim_all_cols {
                (0.42 * band_ux).max(105.0)
            } else {
                (0.52 * band_ux).max(140.0)
            };
            for r in (1..=max_r).rev() {
                let tail_x = band_insts[need - 1].aabb.max_x;
                let prev_x = band_insts[need - 1 - r].aabb.max_x;
                if tail_x - prev_x > jump_thresh
                    && (trim_all_cols
                        || tail_x > max_sheet_len - 720.0
                        || band_pos + 1 == lattice_specs.len())
                {
                    band_insts.truncate(need - r);
                    break;
                }
            }
        }

        // Split top-shelf pieces (`max_x <= prev_max_x + 15`) from main seam body so top-shelf pieces
        // near `x = 0` never block the main body from sliding flush against `prev_max_x`!
        let mut band_top_y = 0.0_f64;
        let mut band_min_y = w;
        let placed_cnt = band_insts.len();
        let mut shelf_part = Vec::new();
        let mut body_part = Vec::with_capacity(placed_cnt);
        if prev_max_x > 50.0 {
            for inst in band_insts {
                if inst.aabb.max_x <= prev_max_x + 15.0 {
                    shelf_part.push(inst);
                } else {
                    body_part.push(inst);
                }
            }
        } else {
            body_part = band_insts;
        }

        let mut copy_cursor = 0usize;
        if !shelf_part.is_empty() {
            slide_band_left(
                prep,
                &mut shelf_part,
                &placed,
                &body_part,
                &mut grid,
                &mut cands,
                band_ux * 1.25,
                margin,
                safe_gap,
                deadline,
            );
            for mut inst in shelf_part {
                inst.set_id = (copy_cursor / q) + 1;
                copy_cursor += 1;
                band_top_y = band_top_y.max(inst.aabb.max_y);
                band_min_y = band_min_y.min(inst.aabb.min_y);
                let id = placed.len();
                grid.upsert(id, inst.aabb);
                placed.push(inst);
            }
        }

        slide_band_left(
            prep,
            &mut body_part,
            &placed,
            &[],
            &mut grid,
            &mut cands,
            band_ux * 1.35,
            margin,
            safe_gap,
            deadline,
        );
        // Per-row staircase seam interlocking: tuck individual rows of `body_part` into concave bays of `placed`
        if variant >= 12 && !placed.is_empty() {
            slide_rows_into_seam(
                prep,
                &mut body_part,
                &placed,
                band_vy,
                &mut grid,
                &mut cands,
                band_ux * 1.25,
                margin,
                safe_gap,
                deadline,
            );
        }
        let mut body_end_x = prev_max_x;
        for mut inst in body_part {
            inst.set_id = (copy_cursor / q) + 1;
            copy_cursor += 1;
            band_top_y = band_top_y.max(inst.aabb.max_y);
            band_min_y = band_min_y.min(inst.aabb.min_y);
            body_end_x = body_end_x.max(inst.aabb.max_x);
            let id = placed.len();
            grid.upsert(id, inst.aabb);
            placed.push(inst);
        }
        if band_top_y > 50.0 && band_top_y < w - 35.0 {
            shelf_ys.push(band_top_y);
        }
        if band_min_y > 35.0 && band_min_y < w - 50.0 && variant >= 12 {
            shelf_ys.push(margin);
        }

        // 90-deg Orthogonal Tail Morphing: if stragglers were trimmed (`copy_cursor < orig_full_len`),
        // immediately try capping the flat seam with the reserved ~90-deg orthogonal cell if it beats a full column!
        if variant >= 12
            && copy_cursor < need
            && orig_full_len == need
            && !is_arc_spec[spec_idx]
        {
            let rem_tail = need - copy_cursor;
            if let Some(orth_cell) = cells[spec_idx]
                .iter()
                .find(|c| (c.members[0].tf.theta - band_theta).sin().abs() >= 0.65)
            {
                let ox_orth = (body_end_x + safe_gap + 0.5).rem_euclid(orth_cell.u.x.max(1.0));
                collect_lattice_sites(
                    prep,
                    orth_cell,
                    ox_orth,
                    margin + 1e-5,
                    rem_tail,
                    max_sheet_len,
                    margin,
                    safe_gap,
                    &placed,
                    &mut grid,
                    &mut cands,
                    &mut trial_sites,
                    deadline,
                );
                if trial_sites.len() == rem_tail {
                    let mut cap_insts = std::mem::take(&mut trial_sites);
                    slide_band_left(
                        prep,
                        &mut cap_insts,
                        &placed,
                        &[],
                        &mut grid,
                        &mut cands,
                        orth_cell.u.x * 1.35,
                        margin,
                        safe_gap,
                        deadline,
                    );
                    let cap_end_x = layout_used_max_x(&cap_insts);
                    if cap_end_x <= body_end_x + band_ux * 0.58 {
                        for mut inst in cap_insts {
                            inst.set_id = (copy_cursor / q) + 1;
                            copy_cursor += 1;
                            let id = placed.len();
                            grid.upsert(id, inst.aabb);
                            placed.push(inst);
                        }
                    }
                }
            }
        }

        for copy_idx in copy_cursor..need {
            deferred_items.push((spec_idx, (copy_idx / q) + 1));
        }
    }

    // Collect all minor pieces + deferred stragglers, sorted largest area first
    for &spec_idx in &tuck_specs {
        if consumed[spec_idx] {
            continue;
        }
        let q = prep.problem.pieces[spec_idx].quantity;
        for sid in 1..=n_sets {
            for _ in 0..q {
                deferred_items.push((spec_idx, sid));
            }
        }
    }
    deferred_items.sort_by(|a, b| {
        prep.pieces[b.0]
            .area
            .partial_cmp(&prep.pieces[a.0].area)
            .unwrap()
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut tuck_protos: Vec<Option<Vec<PlacedInstance>>> = vec![None; prep.pieces.len()];
    let mut max_pw_by_spec = vec![0.0_f64; prep.pieces.len()];
    let mut start_x0_by_spec = vec![0.0_f64; prep.pieces.len()];

    for (k_idx, (spec_idx, set_id)) in deferred_items.into_iter().enumerate() {
        if (k_idx & 3) == 0
            && (Instant::now() >= deadline
                || abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)))
        {
            return None;
        }
        if tuck_protos[spec_idx].is_none() {
            let ps = build_tuck_protos_for_spec(prep, spec_idx, max_sheet_len);
            max_pw_by_spec[spec_idx] = ps
                .iter()
                .map(|p| p.aabb.width())
                .fold(0.0_f64, f64::max);
            tuck_protos[spec_idx] = Some(ps);
        }
        let protos = tuck_protos[spec_idx].as_ref().unwrap();
        let inst = tuck_piece_leftmost(
            prep,
            protos,
            set_id,
            start_x0_by_spec[spec_idx],
            max_sheet_len,
            &shelf_ys,
            &placed,
            &mut grid,
            &mut cands,
        )?;
        if !instance_inside_sheet_len(&inst, prep, max_sheet_len, margin, safe_gap) {
            return None;
        }
        let next_start = if variant >= 12 {
            (inst.aabb.min_x - 42.0 - max_pw_by_spec[spec_idx]).max(0.0)
        } else {
            (inst.aabb.max_x - 26.0 - max_pw_by_spec[spec_idx]).max(0.0)
        };
        if next_start > start_x0_by_spec[spec_idx] {
            start_x0_by_spec[spec_idx] = next_start;
        }
        let id = placed.len();
        grid.upsert(id, inst.aabb);
        placed.push(inst);
    }

    if placed.len() == total_pieces {
        // When checking strictly inside `prep.problem.length`, double-check exact sheet boundary
        if (max_sheet_len - prep.problem.length).abs() <= 1e-6
            && !placed.iter().all(|i| instance_inside_sheet(i, prep, margin))
        {
            return None;
        }
        Some(placed)
    } else {
        None
    }
}

fn try_variant_range_for_n(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_sets: usize,
    v_start: usize,
    v_end: usize,
    abort_on_first: bool,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if Instant::now() >= deadline || v_start >= v_end {
        return None;
    }
    let sheet_l = prep.problem.length;
    let found = AtomicBool::new(false);
    let abort_ref = if abort_on_first || n_sets * prep.pieces_per_set > 700 {
        Some(&found)
    } else {
        None
    };

    let cands: Vec<Vec<PlacedInstance>> = (v_start..v_end)
        .into_par_iter()
        .filter_map(|v| {
            let res = pack_lattice_for_n(prep, cells, n_sets, sheet_l, v, abort_ref, deadline);
            if res.is_some() {
                found.store(true, Ordering::Relaxed);
            }
            res
        })
        .collect();

    cands
        .into_iter()
        .min_by(|a, b| layout_used_max_x(a).partial_cmp(&layout_used_max_x(b)).unwrap())
}

fn try_variants_for_n(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_sets: usize,
    num_variants: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    try_variant_range_for_n(prep, cells, n_sets, 0, num_variants, false, deadline)
}

/// Searches for the highest valid `n` (with minimum `used_max_x`) across V7's 20 lattice band variants
/// using precomputed `cells`. Separated from `compute_all_lattice_cells` so Stage 1C never starves cell angles.
pub fn solve_from_cells(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    deadline: Instant,
) -> Vec<PlacedInstance> {
    if prep.n_max_strict == 0
        || cells.is_empty()
        || cells.iter().all(|c| c.is_empty())
        || Instant::now() >= deadline
    {
        return Vec::new();
    }

    // Area-weighted strip density estimate for initial `n`
    let set_area = prep.problem.set_area().max(1.0);
    let mut weighted_inv = 0.0_f64;
    let mut covered_area = 0.0_f64;
    for (s, pp) in prep.pieces.iter().enumerate() {
        if let Some(c0) = cells[s].first() {
            let a = pp.area * (prep.problem.pieces[s].quantity as f64);
            weighted_inv += a / c0.strip_density.max(0.25);
            covered_area += a;
        }
    }
    let est_dens = if weighted_inv > 1e-6 {
        (covered_area / weighted_inv).clamp(0.45, 0.94)
    } else {
        0.68
    };
    let n_est = (((prep.problem.sheet_area() * est_dens * 0.94) / set_area).floor() as usize)
        .clamp(1, prep.n_max_strict);

    let sheet_l = prep.problem.length;
    let probe_vars = 8usize;
    let full_vars = 20usize;
    let mut best_n = 0usize;
    let mut best_layout = Vec::new();

    if let Some(lay) = try_variants_for_n(prep, cells, n_est, probe_vars, deadline) {
        let ux = layout_used_max_x(&lay);
        best_n = n_est;
        best_layout = lay;
        let mut lo = n_est + 1;
        let mut hi = (((n_est as f64) * (sheet_l * 1.055) / ux.max(100.0)).ceil() as usize)
            .clamp(lo, prep.n_max_strict);
        while lo <= hi && Instant::now() < deadline {
            let mid = lo + (hi - lo) / 2;
            if let Some(higher) = try_variants_for_n(prep, cells, mid, probe_vars, deadline) {
                best_n = mid;
                best_layout = higher;
                lo = mid + 1;
                if mid == hi && hi < prep.n_max_strict {
                    hi = (hi + 2).min(prep.n_max_strict);
                }
            } else {
                hi = mid - 1;
            }
        }
    } else {
        let mut lo = 1usize;
        let mut hi = n_est.saturating_sub(1);
        while lo <= hi && Instant::now() < deadline {
            let mid = lo + (hi - lo) / 2;
            if let Some(lay) = try_variants_for_n(prep, cells, mid, probe_vars, deadline) {
                best_n = mid;
                best_layout = lay;
                lo = mid + 1;
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            }
        }
    }

    // Polish winning `best_n` across all 20 V7 variants (row-seam nesting, 90-deg tail morph,
    // ceiling/floor alternation, dual-lane W-splits & hetero pockets), and probe `best_n + 1` (+2)
    // including Wave-2/3 randomized band-order & dual-lane exploration (`variants 20..100`)!
    if best_n > 0 && Instant::now() < deadline {
        while best_n < prep.n_max_strict && Instant::now() < deadline {
            if let Some(higher) = try_variants_for_n(prep, cells, best_n + 1, full_vars, deadline) {
                best_n += 1;
                best_layout = higher;
                continue;
            }
            if Instant::now() + Duration::from_millis(260) < deadline {
                let rem_w2 = deadline.saturating_duration_since(Instant::now());
                let w2_dl = (Instant::now() + rem_w2.mul_f64(0.40)).min(deadline);
                if let Some(higher) = try_variant_range_for_n(
                    prep,
                    cells,
                    best_n + 1,
                    full_vars,
                    68,
                    true,
                    w2_dl,
                ) {
                    best_n += 1;
                    best_layout = higher;
                    continue;
                }
            }
            if Instant::now() + Duration::from_millis(260) < deadline {
                let rem_w3 = deadline.saturating_duration_since(Instant::now());
                let w3_dl = (Instant::now() + rem_w3.mul_f64(0.35)).min(deadline);
                if let Some(higher) =
                    try_variant_range_for_n(prep, cells, best_n + 1, 68, 116, true, w3_dl)
                {
                    best_n += 1;
                    best_layout = higher;
                    continue;
                }
            }
            if Instant::now() + Duration::from_millis(520) < deadline {
                // Repair instead of Reject: if `best_n + 1` fits within `sheet_l + 60 mm`,
                // run a short (450 ms) local Sparrow repair to nudge it cleanly into `[0, sheet_l]`!
                let probe_dl = (Instant::now() + Duration::from_millis(240)).min(deadline);
                let near_cand = [0usize, 1, 5, 8, 9, 10, 11, 14, 15, 18]
                    .into_par_iter()
                    .filter_map(|v| {
                        let insts = pack_lattice_for_n(
                            prep,
                            cells,
                            best_n + 1,
                            sheet_l + 60.0,
                            v,
                            None,
                            probe_dl,
                        )?;
                        let mx = layout_used_max_x(&insts);
                        if mx <= sheet_l + 60.0 {
                            Some((mx, insts))
                        } else {
                            None
                        }
                    })
                    .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                if let Some((_, cand)) = near_cand {
                    if let Some((rep_insts, _)) = crate::solver::sparrow::repair_near_valid_layout(
                        prep,
                        &cand,
                        best_n + 1,
                        Duration::from_millis(450),
                        deadline,
                    ) {
                        best_n += 1;
                        best_layout = rep_insts;
                        continue;
                    }
                }
            }
            break;
        }
        if Instant::now() < deadline {
            let cur_util = ((best_n as f64) * set_area) / prep.problem.sheet_area().max(1.0);
            let polish_vars = if cur_util < 0.805 { 28 } else { full_vars };
            if let Some(tighter) = try_variants_for_n(prep, cells, best_n, polish_vars, deadline) {
                if best_layout.is_empty()
                    || layout_used_max_x(&tighter) < layout_used_max_x(&best_layout)
                {
                    best_layout = tighter;
                }
            }
        }
    }

    best_layout
}

/// Combined Stage 1C entry point (backwards-compatible wrapper over `compute_all_lattice_cells` + `solve_from_cells`).
pub fn build_and_solve_lattice(
    prep: &PreparedProblem,
    deadline: Instant,
) -> (Vec<Vec<LatticeCell>>, Vec<PlacedInstance>) {
    let now = Instant::now();
    if prep.n_max_strict == 0 || now >= deadline {
        return (Vec::new(), Vec::new());
    }
    let max_copies = prep
        .problem
        .pieces
        .iter()
        .map(|p| p.quantity * prep.n_max_strict)
        .max()
        .unwrap_or(0);
    if max_copies < 3 {
        return (Vec::new(), Vec::new());
    }

    let rem = deadline.saturating_duration_since(now);
    let cell_deadline = (now + Duration::from_secs_f64((rem.as_secs_f64() * 0.42).clamp(0.10, 4.50)))
        .min(deadline);
    let cells = compute_all_lattice_cells(prep, cell_deadline);
    let best_layout = solve_from_cells(prep, &cells, deadline);
    (cells, best_layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_problem_str;
    use crate::solver::{exact_instances_dist, instances_to_solution, STAGE1_SAFE_GAP};
    use crate::verifier::verify_solution;

    #[test]
    fn rectangle_lattice_cell_matches_theoretical_gap_period() {
        let json = r#"{
            "L": 6000, "W": 1500,
            "pieces": [{"id": "R", "quantity": 4, "vertices": [[0,0],[100,0],[100,50],[0,50]]}]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob);
        let cells = best_cells_for_spec(&prep, 0, 4, Instant::now() + Duration::from_secs(2));
        assert!(!cells.is_empty());
        let best_bulk = cells
            .iter()
            .max_by(|a, b| a.bulk_density.partial_cmp(&b.bulk_density).unwrap())
            .unwrap();
        let expected_dens = (100.0 * 50.0) / (101.001 * 51.001);
        assert!(
            (best_bulk.bulk_density - expected_dens).abs() < 4e-3,
            "got bulk_density={}, expected ~{}",
            best_bulk.bulk_density,
            expected_dens
        );
    }

    #[test]
    fn concave_l_and_trapezoid_cells_satisfy_5x5_window_clearance_and_180_gain() {
        let json = r#"{
            "L": 6000, "W": 1500,
            "pieces": [
                {"id": "L", "quantity": 4, "vertices": [[0,0],[160,0],[160,55],[55,55],[55,150],[0,150]]},
                {"id": "T", "quantity": 4, "vertices": [[0,0],[220,0],[160,120],[40,120]]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob);
        for spec_idx in 0..2 {
            let cells =
                best_cells_for_spec(&prep, spec_idx, 5, Instant::now() + Duration::from_secs(2));
            assert!(!cells.is_empty());
            for c in &cells {
                for j in -2..=2isize {
                    for i in -2..=2isize {
                        let d = c.u * (i as f64) + c.v * (j as f64);
                        for (ma_idx, ma) in c.members.iter().enumerate() {
                            for (mb_idx, mb) in c.members.iter().enumerate() {
                                if i == 0 && j == 0 && ma_idx == mb_idx {
                                    continue;
                                }
                                let tb = translate_instance(mb, 0, d);
                                let dist = exact_instances_dist(ma, &tb, &prep);
                                assert!(
                                    dist >= STAGE1_SAFE_GAP - 1e-4,
                                    "spec {} neighbor ({},{}) pair ({},{}) dist {} < 1.001",
                                    spec_idx,
                                    i,
                                    j,
                                    ma_idx,
                                    mb_idx,
                                    dist
                                );
                            }
                        }
                    }
                }
            }
            if spec_idx == 1 {
                // Tapered trapezoid double-lattice (2 members) beats single-piece AABB density (15600 / (221*121) = 0.583)
                let max_dens = cells
                    .iter()
                    .map(|c| c.bulk_density)
                    .fold(0.0_f64, f64::max);
                assert!(max_dens > 0.80, "trapezoid double-lattice density {} <= 0.80", max_dens);
            }
        }
    }

    #[test]
    fn solve_lattice_bands_produces_100_percent_verified_complete_sets() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train")
            .join("set_000000.json");
        let raw = std::fs::read_to_string(&path).unwrap();
        let prob = read_problem_str(&raw).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let (_cells, insts) =
            build_and_solve_lattice(&prep, Instant::now() + Duration::from_secs(12));
        assert!(!insts.is_empty());
        let sol = instances_to_solution(&prep, &insts);
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid, "verifier errors: {:?}", rep.errors);
        assert!(rep.n >= 20, "expected >= 20 valid sets on set_000000, got {}", rep.n);
    }

    #[test]
    fn solve_lattice_bands_set_000020_produces_valid_33_sets() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train")
            .join("set_000020.json");
        if !path.exists() {
            return;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let prob = read_problem_str(&raw).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let (_cells, insts) =
            build_and_solve_lattice(&prep, Instant::now() + Duration::from_secs(12));
        assert!(!insts.is_empty());
        let sol = instances_to_solution(&prep, &insts);
        let rep = verify_solution(&prob, &sol);
        assert!(
            rep.valid,
            "stage1c lattice on set_000020 must have zero gap violations, errors: {:?}",
            rep.errors
        );
        assert!(
            rep.n >= 33,
            "expected >= 33 valid sets on set_000020 from Stage 1C lattice, got {}",
            rep.n
        );
    }

    #[test]
    fn slide_band_left_respects_extra_obs_preventing_shelf_body_collision() {
        // Synthetic regression for shelf_part sliding left into body_part:
        // body piece spans x=[300, 620], y=[100, 200]; shelf piece sits to its right in x=[450, 560], y=[100, 200]
        // (no — disjoint at s=0: body is x=[300, 440], y=[100, 200] + a long arm reaching x=620,
        //  while shelf is x=[442, 542], y=[100, 200] so shelf.max_x < body.max_x!).
        // Sliding shelf_part left without checking body_part as extra_obs would crash shelf into body!
        let json = r#"{
            "L": 2000, "W": 800,
            "pieces": [
                {"id": "L_BODY", "quantity": 1, "vertices": [[0,0],[320,0],[320,40],[140,40],[140,140],[0,140]]},
                {"id": "SHELF", "quantity": 1, "vertices": [[0,0],[100,0],[100,80],[0,80]]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let safe_gap = STAGE1_SAFE_GAP;
        let margin = 1e-4;

        let body_inst = build_instance(&prep, 0, 1, RigidTransform::new(0.0, 300.0, 100.0));
        // Placed right inside the L_BODY notch at x=[442, 542], y=[142, 222]: clear at s=0, max_x=542 < body.max_x=620
        let shelf_inst = build_instance(&prep, 1, 1, RigidTransform::new(0.0, 442.0, 142.0));
        assert!(
            !instances_violate_gap(&body_inst, &shelf_inst, &prep, safe_gap),
            "initial placement must be valid"
        );

        let mut shelf_part = vec![shelf_inst];
        let body_part = vec![body_inst];
        let placed: Vec<PlacedInstance> = Vec::new();
        let mut grid = SpatialIndex::new(2200.0, 800.0, 120.0, 8);
        let mut cands = Vec::new();

        slide_band_left(
            &prep,
            &mut shelf_part,
            &placed,
            &body_part,
            &mut grid,
            &mut cands,
            300.0,
            margin,
            safe_gap,
            Instant::now() + Duration::from_secs(2),
        );

        let dist = exact_instances_dist(&shelf_part[0], &body_part[0], &prep);
        assert!(
            dist >= safe_gap - 1e-4,
            "shelf_part slid into body_part! dist={dist:.6} < {safe_gap}"
        );
    }

    #[test]
    fn slide_band_left_respects_defect_zones_when_placed_is_empty() {
        let json = r#"{
            "L": 2000, "W": 800,
            "pieces": [
                {"id": "R", "quantity": 1, "vertices": [[0,0],[100,0],[100,100],[0,100]]}
            ]
        }"#;
        let mut prob = read_problem_str(json).unwrap();
        // Defect zone blocking x=[50, 150], y=[0, 400]
        prob.constraints.defect_zones.push(vec![
            Vec2::new(50.0, 0.0),
            Vec2::new(150.0, 0.0),
            Vec2::new(150.0, 400.0),
            Vec2::new(50.0, 400.0),
        ]);
        let prep = PreparedProblem::new(prob);
        let safe_gap = STAGE1_SAFE_GAP;
        let margin = 1e-4;

        // First band starts safely to the right of the defect zone at x=[260, 360], y=[100, 200]
        let inst = build_instance(&prep, 0, 1, RigidTransform::new(0.0, 260.0, 100.0));
        let mut band = vec![inst];
        let placed: Vec<PlacedInstance> = Vec::new();
        let mut grid = SpatialIndex::new(2200.0, 800.0, 120.0, 8);
        let mut cands = Vec::new();

        slide_band_left(
            &prep,
            &mut band,
            &placed,
            &[],
            &mut grid,
            &mut cands,
            300.0,
            margin,
            safe_gap,
            Instant::now() + Duration::from_secs(2),
        );

        let d_dz = polygon_polygon_dist(&band[0].world_poly, &prep.problem.constraints.defect_zones[0]);
        assert!(
            d_dz >= safe_gap - 1e-4,
            "first band slid into defect zone! dist={d_dz:.6} < {safe_gap}"
        );
        assert!(
            band[0].aabb.min_x >= 150.0 + safe_gap - 1e-3 && band[0].aabb.min_x < 160.0,
            "expected band to stop near x=151.001, got min_x={:.4}",
            band[0].aabb.min_x
        );
    }

    #[test]
    fn dual_lane_horizontal_split_closes_lateral_waste_strip() {
        // Piece A (450 x 225): solo 6 rows = 1350 mm (150 mm waste strip)
        // Piece B (450 x 175): solo 8 rows = 1400 mm (100 mm waste strip)
        // Dual lane: 5 rows of A (1129 mm) + 2 rows of B (351 mm) = 1481 mm (~98.7% width fill!)
        let json = r#"{
            "L": 6000, "W": 1500,
            "pieces": [
                {"id": "A", "quantity": 5, "vertices": [[0,0],[450,0],[450,225],[0,225]]},
                {"id": "B", "quantity": 2, "vertices": [[0,0],[450,0],[450,175],[0,175]]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let dl = Instant::now() + Duration::from_secs(5);
        let cells = compute_all_lattice_cells(&prep, dl);
        assert!(!cells[0].is_empty() && !cells[1].is_empty());
        let split = find_best_horizontal_lane_split(&cells[0], &cells[1], 1500.0, 1e-4, 1.001, 0);
        assert!(split.is_some(), "expected complementary dual-lane W-split");
        let packed = pack_lattice_for_n(&prep, &cells, 12, 6000.0, 8, None, dl)
            .expect("variant 8 dual-lane should pack 12 sets cleanly");
        let sol = instances_to_solution(&prep, &packed);
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid && rep.n == 12, "errors: {:?}", rep.errors);
    }

    #[test]
    fn curved_arc_locks_unidirectional_nested_lattice_and_packs_at_tail() {
        // Curved waistband arc: ~380 mm chord, ~32 mm thickness, ~75 mm bow -> solidity < 0.72, aspect > 3.5
        // Unidirectional `(((((((` nesting must keep 1-member cells with tight step (~34-42 mm, NOT ~75+ mm)!
        let json = r#"{
            "L": 6000, "W": 1500,
            "pieces": [
                {"id": "BODY", "quantity": 2, "vertices": [[0,0],[420,0],[420,240],[0,240]]},
                {"id": "ARC", "quantity": 4, "vertices": [
                    [0,0],[95,48],[190,68],[285,48],[380,0],
                    [365,-28],[280,14],[190,34],[100,14],[15,-28]
                ]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        assert!(
            detect_curved_arc_chord(&prep, 1).is_some(),
            "ARC should be detected as a curved arc"
        );
        let dl = Instant::now() + Duration::from_secs(5);
        let cells = compute_all_lattice_cells(&prep, dl);
        assert!(!cells[1].is_empty());
        // All cells for ARC must be 1-member unidirectional (never 180-deg hollow `()` pair)
        assert!(cells[1].iter().all(|c| c.members.len() == 1));
        // Must find tight step <= 48 mm (either u.x <= 48 for `(((((((` or v.y <= 48 for stacked `C`)
        let min_step = cells[1]
            .iter()
            .map(|c| c.u.x.min(c.v.y))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_step < 48.0,
            "expected tight unidirectional arc nesting step < 48 mm, got {min_step:.2}"
        );
        let packed = pack_lattice_for_n(&prep, &cells, 12, 6000.0, 0, None, dl)
            .expect("should pack 12 sets with ARC pure block at tail");
        let sol = instances_to_solution(&prep, &packed);
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid && rep.n == 12, "errors: {:?}", rep.errors);
    }

    #[test]
    fn slide_rows_into_seam_nests_independent_rows_into_staircase_pockets() {
        let json = r#"{
            "L": 2000, "W": 800,
            "pieces": [
                {"id": "R", "quantity": 2, "vertices": [[0,0],[200,0],[200,140],[0,140]]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob);
        let safe_gap = STAGE1_SAFE_GAP;
        let margin = 1e-4;

        // Placed staircase: bottom row reaches x=420, top row only reaches x=210
        let p_bot = build_instance(&prep, 0, 1, RigidTransform::new(0.0, 220.0, 10.0));
        let p_top = build_instance(&prep, 0, 1, RigidTransform::new(0.0, 10.0, 200.0));
        let placed = vec![p_bot, p_top];
        let mut grid = SpatialIndex::new(2200.0, 800.0, 120.0, 8);
        for (i, inst) in placed.iter().enumerate() {
            grid.upsert(i, inst.aabb);
        }
        let mut cands = Vec::new();

        // New band starts aligned at x=425 on both rows
        let mut band = vec![
            build_instance(&prep, 0, 2, RigidTransform::new(0.0, 425.0, 10.0)),
            build_instance(&prep, 0, 2, RigidTransform::new(0.0, 425.0, 200.0)),
        ];
        slide_rows_into_seam(
            &prep,
            &mut band,
            &placed,
            190.0,
            &mut grid,
            &mut cands,
            250.0,
            margin,
            safe_gap,
            Instant::now() + Duration::from_secs(2),
        );

        // Bottom row stays >= 421.001, while top row slides deep left into the x=211.001 pocket!
        assert!(band[0].aabb.min_x >= 420.0 + safe_gap - 1e-3);
        assert!(
            band[1].aabb.min_x < 230.0 && band[1].aabb.min_x >= 210.0 + safe_gap - 1e-3,
            "expected top row to nest into staircase pocket (~211 mm), got {:.3}",
            band[1].aabb.min_x
        );
        assert!(exact_instances_dist(&band[0], &band[1], &prep) >= safe_gap - 1e-4);
    }
}
