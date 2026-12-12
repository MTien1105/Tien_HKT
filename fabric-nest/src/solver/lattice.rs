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
    const STEPS: usize = 14;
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
    let diam = comb_w.hypot(comb_h) + safe_gap + 1.0;
    let i_max = ((diam * v.norm()) / det).ceil() as isize + 1;
    let j_max = ((diam * u.norm()) / det).ceil() as isize + 1;
    if i_max > 14 || j_max > 14 {
        return false;
    }
    let diam_sq = diam * diam;
    for j in 0..=j_max {
        let i_start = if j == 0 { 1 } else { -i_max };
        for i in i_start..=i_max {
            let delta = u * (i as f64) + v * (j as f64);
            if delta.norm_sq() > diam_sq {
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
    piece_area: f64,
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
        // Horizontal rows (`u = (ux, 0)`): exact per-column row count across y-phases
        let mut best_cnt = 0usize;
        let mut best_top = 0.0_f64;
        let mut phases = [0.0_f64; 10];
        for p in 0..8 {
            phases[p] = margin + v.y * (p as f64 / 8.0);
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
            let mut cnt = 0usize;
            let mut max_y = 0.0_f64;
            for j in -2..=j_hi {
                let dy = oy + (j as f64) * v.y;
                for m in members {
                    let y0 = m.aabb.min_y + dy;
                    let y1 = m.aabb.max_y + dy;
                    if y0 >= margin && y1 <= sheet_w - margin {
                        cnt += 1;
                        if y1 > max_y {
                            max_y = y1;
                        }
                    }
                }
            }
            if cnt > best_cnt || (cnt == best_cnt && max_y < best_top) {
                best_cnt = cnt;
                best_top = max_y;
            }
        }
        let sd = (best_cnt as f64 * piece_area) / (eff_ux * sheet_w);
        let shelf = if best_cnt > 0 {
            (sheet_w - best_top).max(0.0)
        } else {
            sheet_w
        };
        (sd, shelf)
    } else {
        // Vertical columns (`v = (0, vy)`, `u = (ux, uy)`): average over 8 consecutive columns
        let j_hi = ((sheet_w / v.y).ceil() as isize) + 2;
        let mut best_sum = 0usize;
        let mut best_top = 0.0_f64;
        for p in 0..6 {
            let oy0 = margin + v.y * (p as f64 / 6.0);
            let mut sum = 0usize;
            let mut max_y = 0.0_f64;
            for col in 0..8 {
                let oy = (oy0 + (col as f64) * u.y).rem_euclid(v.y);
                for j in -2..=j_hi {
                    let dy = oy + (j as f64) * v.y;
                    for m in members {
                        let y0 = m.aabb.min_y + dy;
                        let y1 = m.aabb.max_y + dy;
                        if y0 >= margin && y1 <= sheet_w - margin {
                            sum += 1;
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
        let avg_cnt = (best_sum as f64) / 8.0;
        let sd = (avg_cnt * piece_area) / (eff_ux * sheet_w);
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
        let mut row_obs = Vec::with_capacity(members.len() * 5);
        for k in -2..=2isize {
            let d = Vec2::new((k as f64) * ux, 0.0);
            for m in &members {
                row_obs.push(translate_instance(m, 0, d));
            }
        }
        let mut best_vy: Option<(f64, f64)> = None;
        let mut shifted = Vec::with_capacity(members.len());
        for s in 0..12 {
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
                if best_vy.map_or(true, |(_, by)| vy < by) {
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
        let mut col_obs = Vec::with_capacity(members.len() * 5);
        for k in -2..=2isize {
            let d = Vec2::new(0.0, (k as f64) * vy);
            for m in &members {
                col_obs.push(translate_instance(m, 0, d));
            }
        }
        let mut best_ux: Option<(f64, f64)> = None;
        let mut shifted = Vec::with_capacity(members.len());
        for s in 0..12 {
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
                if best_ux.map_or(true, |(bx, _)| ux < bx) {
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
    let area = prep.pieces[spec_idx].area;
    let bulk_density = ((members.len() as f64) * area) / det;
    let (strip_density, top_shelf_h) =
        eval_strip_metrics(&members, comb_w, u, v, area, sheet_w, margin);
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
    out: &mut Vec<LatticeCell>,
) {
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
    if sh * 2.0 + safe_gap <= sheet_w {
        if let Some(c) = fit_lattice_cell(spec_idx, single_m.clone(), sw, sh, false, prep, safe_gap)
        {
            out.push(c);
        }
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

    // 2a. Compact flat-seam single-pair docking (zero horizontal overhang at band seams!)
    let mut best_v_brick: Option<(f64, PlacedInstance)> = None;
    for i in 0..7 {
        let frac = (i as f64 / 6.0) - 0.5;
        let dx = 0.5 * (sw - w1) + frac * 0.72 * sw;
        let p1_dx = [translate_instance(p1_base, 0, Vec2::new(dx, 0.0))];
        if let Some(dy) = min_clear_shift(
            &single_m,
            &p1_dx,
            Vec2::new(0.0, 1.0),
            -0.75 * h1,
            sh + safe_gap + 0.5,
            prep,
            safe_gap,
        ) {
            let placed_p1 = translate_instance(&p1_dx[0], 0, Vec2::new(0.0, dy));
            let comb = p0.aabb.union(placed_p1.aabb);
            if comb.height() <= sheet_w - 2e-4 {
                let box_area = comb.width() * comb.height();
                if best_v_brick.as_ref().map_or(true, |(ba, _)| box_area < *ba) {
                    best_v_brick = Some((box_area, placed_p1));
                }
            }
        }
    }
    let mut brick_v_dx = f64::NAN;
    if let Some((_, partner)) = best_v_brick {
        brick_v_dx = partner.aabb.min_x;
        let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
        if let Some(c) = fit_lattice_cell(spec_idx, cm.clone(), cw, ch, true, prep, safe_gap) {
            out.push(c);
        }
        if ch <= sheet_w * 0.65 {
            if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                out.push(c);
            }
        }
    }

    let mut best_h_brick: Option<(f64, PlacedInstance)> = None;
    for i in 0..7 {
        let frac = (i as f64 / 6.0) - 0.5;
        let dy = 0.5 * (sh - h1) + frac * 0.72 * sh;
        let p1_dy = [translate_instance(p1_base, 0, Vec2::new(0.0, dy))];
        if let Some(dx) = min_clear_shift(
            &single_m,
            &p1_dy,
            Vec2::new(1.0, 0.0),
            -0.75 * w1,
            sw + safe_gap + 0.5,
            prep,
            safe_gap,
        ) {
            let placed_p1 = translate_instance(&p1_dy[0], 0, Vec2::new(dx, 0.0));
            let comb = p0.aabb.union(placed_p1.aabb);
            if comb.height() <= sheet_w - 2e-4 {
                let box_area = comb.width() * comb.height();
                if best_h_brick.as_ref().map_or(true, |(ba, _)| box_area < *ba) {
                    best_h_brick = Some((box_area, placed_p1));
                }
            }
        }
    }
    if let Some((_, partner)) = best_h_brick {
        let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
        if let Some(c) = fit_lattice_cell(spec_idx, cm.clone(), cw, ch, true, prep, safe_gap) {
            out.push(c);
        }
        if ch <= sheet_w * 0.65 {
            if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, false, prep, safe_gap) {
                out.push(c);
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
        for i in 0..8 {
            let dx = ux0 * (i as f64 / 8.0) - 0.5 * ux0;
            let p1_dx = [translate_instance(p1_base, 0, Vec2::new(dx, 0.0))];
            if let Some(dy) = min_clear_shift(
                &row3,
                &p1_dx,
                Vec2::new(0.0, 1.0),
                -0.85 * h1,
                sh + safe_gap + 0.5,
                prep,
                safe_gap,
            ) {
                let placed_p1 = translate_instance(&p1_dx[0], 0, Vec2::new(0.0, dy));
                let comb = p0.aabb.union(placed_p1.aabb);
                if comb.height() <= sheet_w - 2e-4 {
                    let h_span = comb.height();
                    if best_valley_v.as_ref().map_or(true, |(bh, _)| h_span < *bh) {
                        best_valley_v = Some((h_span, placed_p1));
                    }
                }
            }
        }
        if let Some((_, partner)) = best_valley_v {
            if !brick_v_dx.is_finite() || (partner.aabb.min_x - brick_v_dx).abs() > 8.0 {
                let (cm, cw, ch) = normalize_cluster(vec![p0.clone(), partner]);
                if let Some(c) = fit_lattice_cell(spec_idx, cm, cw, ch, true, prep, safe_gap) {
                    out.push(c);
                }
            }
        }
    }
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
    let min_gate = (set_area * 0.015).min(2400.0);
    let max_pa = prep.pieces.iter().map(|p| p.area).fold(0.0_f64, f64::max);
    if max_pa >= min_gate && pp.area * (spec.quantity as f64) < min_gate {
        return Vec::new();
    }
    let is_secondary = max_pa >= min_gate && pp.area * (spec.quantity as f64) < set_area * 0.055;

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
        let bases = [
            (Vec2::new(d, 0.0), Vec2::new(0.5 * d, h_hex)),
            (Vec2::new(h_hex, 0.5 * d), Vec2::new(0.0, d)),
            (Vec2::new(d, 0.0), Vec2::new(0.0, d)),
        ];
        let mut cells = Vec::new();
        for (u, v) in bases {
            if verify_lattice_basis(&members, cw, ch, u, v, prep, safe_gap) {
                let det = u.cross(v).abs();
                let bulk_density = pp.area / det;
                let (strip_density, top_shelf_h) =
                    eval_strip_metrics(&members, cw, u, v, pp.area, prep.problem.width, 1e-4);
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
        let grid_steps = if is_secondary {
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

    let mut all_cells = Vec::with_capacity(thetas.len() * 3);
    for &th in &thetas {
        if Instant::now() >= deadline {
            break;
        }
        evaluate_angle_cells(prep, spec_idx, th, safe_gap, &mut all_cells);
    }

    // Local angle polish (+-2.0 deg, +-0.8 deg) around top 2 strip-fit winners to snap onto row-count cliffs
    if continuous && !is_secondary && !all_cells.is_empty() && Instant::now() < deadline {
        all_cells.sort_by(|a, b| b.strip_density.partial_cmp(&a.strip_density).unwrap());
        let mut refine_seeds = Vec::with_capacity(2);
        for c in &all_cells {
            let th0 = c.members[0].tf.theta.rem_euclid(PI);
            if !refine_seeds.iter().any(|&e: &f64| (e - th0).abs() < 0.05) {
                refine_seeds.push(th0);
                if refine_seeds.len() >= 2 {
                    break;
                }
            }
        }
        for base_th in refine_seeds {
            for deg in [-2.0_f64, -0.8, 0.8, 2.0] {
                if Instant::now() >= deadline {
                    break;
                }
                let th = (base_th + deg.to_radians()).rem_euclid(PI);
                evaluate_angle_cells(prep, spec_idx, th, safe_gap, &mut all_cells);
            }
        }
    }

    if all_cells.is_empty() {
        return Vec::new();
    }

    // Select diverse top-K: keep both flat-seam bricks and valley-interlocked cells
    let is_distinct = |cand: &LatticeCell, picked: &[LatticeCell]| -> bool {
        !picked.iter().any(|p| {
            p.members.len() == cand.members.len()
                && (p.u.x - cand.u.x).abs() < 2.5
                && (p.v.y - cand.v.y).abs() < 2.5
                && (p.comb_w - cand.comb_w).abs() < 8.0
        })
    };

    let mut selected = Vec::with_capacity(k);
    all_cells.sort_by(|a, b| b.strip_density.partial_cmp(&a.strip_density).unwrap());
    let strip_quota = ((k * 3) / 5).max(1);
    for c in &all_cells {
        if selected.len() >= strip_quota {
            break;
        }
        if is_distinct(c, &selected) {
            selected.push(c.clone());
        }
    }

    all_cells.sort_by(|a, b| b.bulk_density.partial_cmp(&a.bulk_density).unwrap());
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
        .map(|spec_idx| best_cells_for_spec(prep, spec_idx, 6, deadline))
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
) {
    out_sites.clear();
    let w = prep.problem.width;
    if cell.u.y.abs() <= 1e-9 {
        // Horizontal rows: `u = (ux, 0)`, `v = (vx, vy)`
        let j_min = ((-cell.comb_h - oy) / cell.v.y).floor() as isize - 1;
        let j_max = ((w - oy) / cell.v.y).ceil() as isize + 1;
        let n_rows = (j_max - j_min + 1).max(1) as usize;
        let stop_cap = need + n_rows * cell.members.len() * 2 + 4;

        let max_steps = ((max_sheet_len + cell.comb_w * 2.0) / cell.u.x).ceil() as isize + 4;
        for step in 0..max_steps {
            let mut any_in_range = false;
            for j in j_min..=j_max {
                let dy = oy + (j as f64) * cell.v.y;
                if dy + cell.comb_h < margin || dy > w - margin {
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
                        || by0 < margin
                        || bx1 > max_sheet_len - margin
                        || by1 > w - margin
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
        let rows_est = ((w / cell.v.y).ceil() as usize).max(1);
        let stop_cap = need + rows_est * cell.members.len() * 2 + 4;

        for i in i_min..=i_max {
            let dx = ox + (i as f64) * cell.u.x;
            if dx + cell.comb_w < margin {
                continue;
            }
            if dx > max_sheet_len - margin {
                break;
            }
            let base_y = oy + (i as f64) * cell.u.y;
            let j_min = ((-cell.comb_h - base_y) / cell.v.y).floor() as isize - 1;
            let j_max = ((w - base_y) / cell.v.y).ceil() as isize + 1;
            for j in j_min..=j_max {
                let dy = base_y + (j as f64) * cell.v.y;
                if dy + cell.comb_h < margin || dy > w - margin {
                    continue;
                }
                let delta = Vec2::new(dx, dy);
                for m in &cell.members {
                    if m.aabb.min_x + dx < margin
                        || m.aabb.min_y + dy < margin
                        || m.aabb.max_x + dx > max_sheet_len - margin
                        || m.aabb.max_y + dy > w - margin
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

/// Slides a newly poured band rigidly along `-x` until exact `safe_gap` contact with `placed` or `x = margin`.
fn slide_band_left(
    prep: &PreparedProblem,
    band: &mut [PlacedInstance],
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    max_slide: f64,
    margin: f64,
    safe_gap: f64,
) {
    if band.is_empty() {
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
    if placed.is_empty() {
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
        }
        true
    };

    const STEPS: usize = 10;
    let mut best_s = 0.0_f64;
    let mut bad_s = None;
    for k in 1..=STEPS {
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

fn build_tuck_protos_for_spec(
    prep: &PreparedProblem,
    spec_idx: usize,
    max_sheet_len: f64,
) -> Vec<PlacedInstance> {
    let pp = &prep.pieces[spec_idx];
    let w = prep.problem.width;
    let pad = 1e-4 + 1e-6;
    let is_small = pp.area < 7500.0;
    let max_ang = if matches!(prep.problem.pieces[spec_idx].shape, Shape::Circle { .. }) {
        1usize
    } else if is_small {
        4usize
    } else {
        10usize
    };

    let mut angles: Vec<f64> = Vec::with_capacity(max_ang);
    if let Some(sp) = &pp.self_pair {
        angles.push(sp.base_theta);
        if angles.len() < max_ang && (sp.partner_theta - sp.base_theta).abs() > 0.01 {
            angles.push(sp.partner_theta);
        }
    }
    for &a in &pp.candidate_angles {
        if angles.len() >= max_ang {
            break;
        }
        if !angles.iter().any(|&b| {
            let d = (a - b).abs().rem_euclid(TAU);
            d < 0.01 || (TAU - d) < 0.01
        }) {
            angles.push(a);
        }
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
    let pad = margin + 1e-6;
    let safe_gap = prep.problem.constraints.gap.max(0.0) + 0.001;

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
                .map_or(true, |(bs, bw, _, _, _, _, _, _)| (score_x, wall_dist) < (*bs, *bw))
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
    let tuck_q1_panels = has_multi_q_major && (variant % 4 == 3 || variant == 10);

    let mut lattice_specs = Vec::new();
    let mut tuck_specs = Vec::new();
    for s in 0..prep.pieces.len() {
        let q = prep.problem.pieces[s].quantity;
        if q == 0 {
            continue;
        }
        let is_lat = !cells[s].is_empty()
            && n_sets * q >= 3
            && !(tuck_q1_panels && q == 1)
            && (all_small || prep.pieces[s].area * (q as f64) >= area_gate);
        if is_lat {
            lattice_specs.push(s);
        } else {
            tuck_specs.push(s);
        }
    }
    if lattice_specs.is_empty() {
        return None;
    }

    // Order lattice bands according to `variant`
    match variant % 6 {
        0 | 1 => {
            lattice_specs.sort_by(|&a, &b| {
                let ta = prep.pieces[a].area * (prep.problem.pieces[a].quantity as f64);
                let tb = prep.pieces[b].area * (prep.problem.pieces[b].quantity as f64);
                tb.partial_cmp(&ta).unwrap()
            });
        }
        2 => {
            // Shelf-donor bands (usable 110..380 mm top shelf) first so later bands pour into their top shelves!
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
            // Smallest major bands first -> largest panel last so its tail stragglers rotate 90 deg at the right edge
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

    for (band_pos, &spec_idx) in lattice_specs.iter().enumerate() {
        if Instant::now() >= deadline
            || abort_flag.is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return None;
        }
        let q = prep.problem.pieces[spec_idx].quantity;
        let need = n_sets * q;
        let prev_max_x = layout_used_max_x(&placed);
        let mut best_band: Option<(f64, usize, Vec<PlacedInstance>, f64)> = None;

        let max_cells_try = cells[spec_idx].len().min(if total_pieces > 500 { 2 } else { 3 });
        for ci in 0..max_cells_try {
            let pick_idx = if prefer_bulk_cell && cells[spec_idx].len() > 1 {
                (cells[spec_idx].len() - 1 - ci) % cells[spec_idx].len()
            } else if variant >= 6 {
                (ci + variant + band_pos) % cells[spec_idx].len()
            } else {
                ci
            };
            let cell = &cells[spec_idx][pick_idx];
            let ux = cell.u.x.max(1.0);
            let vy = cell.v.y.max(1.0);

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
            let est_rows = (((w - 2.0 * margin) / vy).floor() as isize).max(0);
            let top_oy =
                (w - margin - 1e-5 - top_m - (est_rows as f64) * vy).rem_euclid(vy) + margin;
            let y_phases = [
                margin + 1e-5,
                top_oy,
                margin + 0.35 * vy,
                margin + 0.70 * vy,
            ];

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
                    );
                    if trial_sites.is_empty() {
                        continue;
                    }
                    let got = trial_sites.len();
                    let max_defer = (need / 4).clamp(1, 6);
                    if got + max_defer < need {
                        continue;
                    }
                    let end_x = trial_sites.last().unwrap().aabb.max_x;
                    // Rank primarily by placing more pieces (`got`), then smaller `end_x`
                    let better = match &best_band {
                        None => true,
                        Some((b_end, b_got, _, _)) => {
                            got > *b_got || (got == *b_got && end_x + 0.5 < *b_end)
                        }
                    };
                    if better {
                        best_band = Some((end_x, got, trial_sites.clone(), ux));
                    }
                }
            }
        }

        let Some((_, _, mut band_insts, band_ux)) = best_band.take() else {
            return None;
        };

        // Optional straggler trim: if 1..2 tail pieces jump a whole new column near the right end, defer them
        if trim_stragglers && band_insts.len() == need && need >= 6 {
            for r in (1..=2usize).rev() {
                let tail_x = band_insts[need - 1].aabb.max_x;
                let prev_x = band_insts[need - 1 - r].aabb.max_x;
                if tail_x - prev_x > (0.55 * band_ux).max(150.0)
                    && (tail_x > max_sheet_len - 650.0 || band_pos + 1 == lattice_specs.len())
                {
                    band_insts.truncate(need - r);
                    break;
                }
            }
        }

        // Split top-shelf pieces (`max_x <= prev_max_x + 15`) from main seam body so top-shelf pieces
        // near `x = 0` never block the main body from sliding flush against `prev_max_x`!
        let mut band_top_y = 0.0_f64;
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
                &mut grid,
                &mut cands,
                band_ux * 1.25,
                margin,
                safe_gap,
            );
            for mut inst in shelf_part {
                inst.set_id = (copy_cursor / q) + 1;
                copy_cursor += 1;
                if inst.aabb.max_y > band_top_y {
                    band_top_y = inst.aabb.max_y;
                }
                let id = placed.len();
                grid.upsert(id, inst.aabb);
                placed.push(inst);
            }
        }

        slide_band_left(
            prep,
            &mut body_part,
            &placed,
            &mut grid,
            &mut cands,
            band_ux * 1.25,
            margin,
            safe_gap,
        );
        for mut inst in body_part {
            inst.set_id = (copy_cursor / q) + 1;
            copy_cursor += 1;
            if inst.aabb.max_y > band_top_y {
                band_top_y = inst.aabb.max_y;
            }
            let id = placed.len();
            grid.upsert(id, inst.aabb);
            placed.push(inst);
        }
        if band_top_y > 50.0 && band_top_y < w - 35.0 {
            shelf_ys.push(band_top_y);
        }
        for copy_idx in placed_cnt..need {
            deferred_items.push((spec_idx, (copy_idx / q) + 1));
        }
    }

    // Collect all minor pieces + deferred stragglers, sorted largest area first
    for &spec_idx in &tuck_specs {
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
        if (k_idx & 15) == 0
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
        // Monotonic cursor: future identical pieces cannot finish >25 mm left of `inst.aabb.max_x`
        let next_start = (inst.aabb.max_x - 26.0 - max_pw_by_spec[spec_idx]).max(0.0);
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

fn try_variants_for_n(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_sets: usize,
    num_variants: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if Instant::now() >= deadline {
        return None;
    }
    let sheet_l = prep.problem.length;
    let found = AtomicBool::new(false);
    // Do NOT abort sibling variants when one succeeds if piece count is moderate: keeping the shortest `used_max_x`
    // gives Stage 2 dramatically more right-tail slack! Only early-abort above 700 pieces to save CPU.
    let abort_ref = if n_sets * prep.pieces_per_set > 700 {
        Some(&found)
    } else {
        None
    };

    let cands: Vec<Vec<PlacedInstance>> = (0..num_variants)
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

/// Stage 1C entry point: precomputes per-spec lattice cells (reused by Stage 2 `LatticeSeed`)
/// and searches for the highest valid `n` (with minimum `used_max_x`) inside `deadline`.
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
    let cell_deadline = (now + Duration::from_secs_f64((rem.as_secs_f64() * 0.38).clamp(0.08, 0.90)))
        .min(deadline);
    let cells = compute_all_lattice_cells(prep, cell_deadline);
    if cells.iter().all(|c| c.is_empty()) || Instant::now() >= deadline {
        return (cells, Vec::new());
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
    let probe_vars = 6usize;
    let mut best_n = 0usize;
    let mut best_layout = Vec::new();

    if let Some(lay) = try_variants_for_n(prep, &cells, n_est, probe_vars, deadline) {
        let ux = layout_used_max_x(&lay);
        best_n = n_est;
        best_layout = lay;
        // Secant jump bracket from measured `ux` instead of stepping +1 from 4700 mm
        let mut lo = n_est + 1;
        let mut hi = (((n_est as f64) * (sheet_l * 1.05) / ux.max(100.0)).ceil() as usize)
            .clamp(lo, prep.n_max_strict);
        while lo <= hi && Instant::now() < deadline {
            let mid = lo + (hi - lo) / 2;
            if let Some(higher) = try_variants_for_n(prep, &cells, mid, probe_vars, deadline) {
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
            if let Some(lay) = try_variants_for_n(prep, &cells, mid, probe_vars, deadline) {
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

    // Polish winning `best_n` across all 12 variants for minimum `used_max_x`, then probe `best_n + 1` with 12 variants
    if best_n > 0 && Instant::now() < deadline {
        if best_n < prep.n_max_strict {
            if let Some(higher) = try_variants_for_n(prep, &cells, best_n + 1, 12, deadline) {
                best_n += 1;
                best_layout = higher;
            }
        }
        if Instant::now() < deadline {
            if let Some(tighter) = try_variants_for_n(prep, &cells, best_n, 12, deadline) {
                if best_layout.is_empty()
                    || layout_used_max_x(&tighter) < layout_used_max_x(&best_layout)
                {
                    best_layout = tighter;
                }
            }
        }
    }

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
            .join("ab_in")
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
}
