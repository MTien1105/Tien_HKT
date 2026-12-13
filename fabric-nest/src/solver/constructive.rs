//! Stage 1B (`constructive.rs`): V2 Global Multi-Set Constructive Packing
//! - Fine `6.0 mm` `[u64; 4]` bitset with pre-shifted row masks (L1 sequential scan, zero shift inside x-loop)
//! - True Gravity Bracket-and-Bisect (`-x -> +-y -> -x`): never leaves pieces floating in mid-air!
//! - Exact Flush-Y neighbor contact snapping + 180-degree self-interlocking pair placement

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::geom::distance::{
    circle_inside_sheet, point_in_polygon, point_to_polygon_boundary_dist, polygon_circle_dist,
    polygon_inside_sheet, polygon_polygon_dist,
};
use crate::geom::{RigidTransform, Vec2};
use crate::model::Shape;
use crate::solver::{
    build_instance, chunk_pair_clear_dx, instances_violate_gap, translate_instance, PlacedInstance,
    PreparedProblem, STAGE1_SAFE_GAP,
};
use crate::spatial::SpatialIndex;

const ROWS: usize = 250; // 6.0 mm fine cells across W = 1500 mm, fits in [u64; 4]!

#[derive(Clone)]
struct BitsetSheet {
    cell: f64,
    cols: usize,
    rows: usize,
    data: Vec<[u64; 4]>,
}

impl BitsetSheet {
    fn new(length: f64, width: f64) -> Self {
        let cell = (width / (ROWS as f64)).max(2.0);
        let cols = ((length / cell).ceil() as usize).max(1);
        let rows = ((width / cell).floor() as usize).clamp(1, ROWS);
        let mut data = vec![[0u64; 4]; cols];
        if rows < 256 {
            let top_word = rows / 64;
            let rem = rows % 64;
            for col in &mut data {
                for w in (top_word + 1)..4 {
                    col[w] = u64::MAX;
                }
                if top_word < 4 {
                    col[top_word] = if rem > 0 { !((1u64 << rem) - 1) } else { u64::MAX };
                }
            }
        }
        Self {
            cell,
            cols,
            rows,
            data,
        }
    }

    #[inline]
    fn fits_preshifted(&self, gx: usize, shifted_cols: &[[u64; 4]]) -> bool {
        let n = shifted_cols.len();
        if gx + n > self.cols {
            return false;
        }
        let c0 = &self.data[gx];
        let m0 = &shifted_cols[0];
        if (c0[0] & m0[0]) | (c0[1] & m0[1]) | (c0[2] & m0[2]) | (c0[3] & m0[3]) != 0 {
            return false;
        }
        if n > 1 {
            let cl = &self.data[gx + n - 1];
            let ml = &shifted_cols[n - 1];
            if (cl[0] & ml[0]) | (cl[1] & ml[1]) | (cl[2] & ml[2]) | (cl[3] & ml[3]) != 0 {
                return false;
            }
        }
        for dx in 1..n.saturating_sub(1) {
            let c = &self.data[gx + dx];
            let m = &shifted_cols[dx];
            if (c[0] & m[0]) | (c[1] & m[1]) | (c[2] & m[2]) | (c[3] & m[3]) != 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn stamp(&mut self, gx: usize, gy: usize, stamp_cols: &[[u64; 4]]) {
        let word_shift = gy / 64;
        let bit_shift = gy % 64;
        for (dx, m) in stamp_cols.iter().enumerate() {
            if gx + dx >= self.cols {
                break;
            }
            let shifted = shift_mask_up(m, word_shift, bit_shift);
            let dst = &mut self.data[gx + dx];
            dst[0] |= shifted[0];
            dst[1] |= shifted[1];
            dst[2] |= shifted[2];
            dst[3] |= shifted[3];
        }
    }
}

#[inline]
fn shift_mask_up(m: &[u64; 4], word_shift: usize, bit_shift: usize) -> [u64; 4] {
    let mut out = [0u64; 4];
    if word_shift >= 4 {
        return out;
    }
    if bit_shift == 0 {
        for i in 0..(4 - word_shift) {
            out[i + word_shift] = m[i];
        }
    } else {
        let inv = 64 - bit_shift;
        for i in 0..(4 - word_shift) {
            out[i + word_shift] |= m[i] << bit_shift;
            if i + word_shift + 1 < 4 {
                out[i + word_shift + 1] |= m[i] >> inv;
            }
        }
    }
    out
}

fn preshift_into(mask_cols: &[[u64; 4]], gy: usize, out: &mut Vec<[u64; 4]>) {
    out.clear();
    let ws = gy / 64;
    let bs = gy % 64;
    out.reserve(mask_cols.len());
    for m in mask_cols {
        out.push(shift_mask_up(m, ws, bs));
    }
}

struct RotatedProto {
    theta: f64,
    proto: PlacedInstance,
    off_x: f64,
    off_y: f64,
    pw: f64,
    ph: f64,
    span_gx: usize,
    span_gy: usize,
    strict_mask: Vec<[u64; 4]>,
}

fn build_rotated_protos(prep: &PreparedProblem, cell: f64) -> Vec<Vec<RotatedProto>> {
    let margin = 1e-4;
    let continuous = matches!(
        prep.problem.constraints.rotation,
        crate::model::RotationPolicy::Continuous
    );
    let mut host_extra: Vec<Vec<f64>> = vec![Vec::new(); prep.pieces.len()];
    for pp in &prep.pieces {
        if let Some(pm) = &pp.pocket_mate {
            host_extra[pm.host_spec].push(pm.host_theta);
            if continuous {
                host_extra[pm.host_spec]
                    .push((pm.host_theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU));
            }
        }
    }

    prep.pieces
        .iter()
        .enumerate()
        .map(|(spec_idx, pp)| {
            let mut angles: Vec<f64> = Vec::with_capacity(22);
            let push_uniq = |list: &mut Vec<f64>, a: f64| {
                if !list.iter().any(|&b| {
                    let d = (a - b).abs().rem_euclid(std::f64::consts::TAU);
                    d < 0.01 || (std::f64::consts::TAU - d) < 0.01
                }) {
                    list.push(a);
                }
            };
            if let Some(chord_ang) = crate::solver::lattice::detect_curved_arc_chord(prep, spec_idx)
            {
                if continuous {
                    let tv = (std::f64::consts::FRAC_PI_2 - chord_ang)
                        .rem_euclid(std::f64::consts::TAU);
                    let th = (-chord_ang).rem_euclid(std::f64::consts::TAU);
                    for a in [
                        tv,
                        (tv + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU),
                        th,
                        (th + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU),
                    ] {
                        push_uniq(&mut angles, a);
                    }
                }
            }
            if let Some(sp) = &pp.self_pair {
                push_uniq(&mut angles, sp.base_theta);
                push_uniq(&mut angles, sp.partner_theta);
            }
            if let Some(pm) = &pp.pocket_mate {
                push_uniq(&mut angles, pm.guest_theta);
                if continuous {
                    push_uniq(
                        &mut angles,
                        (pm.guest_theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU),
                    );
                }
            }
            for &ha in &host_extra[spec_idx] {
                push_uniq(&mut angles, ha);
            }
            for &a in pp.candidate_angles.iter().take(16) {
                push_uniq(&mut angles, a);
            }

            angles
                .into_iter()
                .take(16)
                .filter_map(|theta| {
                    let proto = build_instance(
                        prep,
                        spec_idx,
                        1,
                        RigidTransform::around_pivot(theta, pp.pivot, Vec2::ZERO),
                    );
                    let pw = proto.aabb.width();
                    let ph = proto.aabb.height();
                    let pad = margin + 1e-6;
                    if pw + 2.0 * pad > prep.problem.length
                        || ph + 2.0 * pad > prep.problem.width
                    {
                        return None;
                    }
                    let off_x = -proto.aabb.min_x + pad;
                    let off_y = -proto.aabb.min_y + pad;
                    let span_gx = ((pw / cell).ceil() as usize).max(1);
                    let span_gy = ((ph / cell).ceil() as usize).max(1);
                    if span_gy > ROWS {
                        return None;
                    }

                    let mut strict_mask = vec![[0u64; 4]; span_gx];
                    let shrink = 0.62 * cell;
                    match &prep.problem.pieces[spec_idx].shape {
                        Shape::Circle { radius } => {
                            let eff_r = (radius - shrink).max(0.0);
                            if eff_r > 0.0 {
                                let eff_r2 = eff_r * eff_r;
                                for gx in 0..span_gx {
                                    let lx = proto.aabb.min_x + (gx as f64 + 0.5) * cell;
                                    for gy in 0..span_gy {
                                        let ly = proto.aabb.min_y + (gy as f64 + 0.5) * cell;
                                        let d2 = (lx - proto.world_center.x).powi(2)
                                            + (ly - proto.world_center.y).powi(2);
                                        if d2 <= eff_r2 {
                                            strict_mask[gx][gy / 64] |= 1u64 << (gy % 64);
                                        }
                                    }
                                }
                            }
                        }
                        Shape::Polygon { .. } => {
                            if pw > 2.0 * cell && ph > 2.0 * cell {
                                for gx in 0..span_gx {
                                    let lx = proto.aabb.min_x + (gx as f64 + 0.5) * cell;
                                    for gy in 0..span_gy {
                                        let ly = proto.aabb.min_y + (gy as f64 + 0.5) * cell;
                                        let pt = Vec2::new(lx, ly);
                                        if point_in_polygon(pt, &proto.world_poly)
                                            && point_to_polygon_boundary_dist(pt, &proto.world_poly)
                                                >= shrink
                                        {
                                            strict_mask[gx][gy / 64] |= 1u64 << (gy % 64);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Some(RotatedProto {
                        theta,
                        proto,
                        off_x,
                        off_y,
                        pw,
                        ph,
                        span_gx,
                        span_gy,
                        strict_mask,
                    })
                })
                .collect()
        })
        .collect()
}

pub fn solve_global_constructive(
    prep: &PreparedProblem,
    n_floor: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if prep.n_max_strict == 0 || n_floor >= prep.n_max_strict || Instant::now() >= deadline {
        return None;
    }

    let sheet_template = BitsetSheet::new(prep.problem.length, prep.problem.width);
    let protos = build_rotated_protos(prep, sheet_template.cell);
    if protos.iter().any(|p| p.is_empty()) {
        return None;
    }

    let mut best_sol: Option<Vec<PlacedInstance>> = None;
    let mut lo = n_floor + 1;
    let mut hi = prep.n_max_strict;

    if let Some(sol_lo) = try_pack_n_parallel(prep, &protos, &sheet_template, lo, deadline) {
        let mut cur_best_n = lo;
        let used_mx = sol_lo
            .iter()
            .map(|i| i.aabb.max_x)
            .fold(1.0_f64, f64::max);
        best_sol = Some(sol_lo);
        lo = cur_best_n + 1;
        let slack_jump = if used_mx < prep.problem.length * 0.94 {
            (((cur_best_n as f64) * (prep.problem.length - used_mx) / used_mx * 0.45) as usize)
                .max(1)
        } else {
            1usize
        };
        let mut step = slack_jump;
        while lo <= hi && Instant::now() < deadline {
            let probe = (cur_best_n + step).min(hi);
            if let Some(sol_p) =
                try_pack_n_parallel(prep, &protos, &sheet_template, probe, deadline)
            {
                cur_best_n = probe;
                best_sol = Some(sol_p);
                lo = cur_best_n + 1;
                step *= 2;
            } else {
                hi = probe - 1;
                break;
            }
        }
    } else {
        if n_floor > 0 {
            return None;
        }
        hi = hi.min(64);
    }

    while lo <= hi && Instant::now() < deadline {
        let mid = lo + (hi - lo) / 2;
        if let Some(sol) = try_pack_n_parallel(prep, &protos, &sheet_template, mid, deadline) {
            best_sol = Some(sol);
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }

    // Post-search compactness pass on >650-piece sets: once `final_n` is locked in via fast `find_map_any`,
    // evaluate the 4 width-knapsack variants once in parallel to pick the shortest `used_max_x`!
    if let Some(ref cur) = best_sol {
        let final_n = cur.len() / prep.pieces_per_set.max(1);
        if final_n * prep.pieces_per_set > 650
            && Instant::now() + std::time::Duration::from_millis(180) < deadline
        {
            let cur_mx = cur.iter().map(|i| i.aabb.max_x).fold(0.0_f64, f64::max);
            let compact_cap = (Instant::now() + std::time::Duration::from_millis(480)).min(deadline);
            let compact_strats: [usize; 4] = [8, 9, 6, 7];
            if let Some((best_mx, tighter)) = compact_strats
                .par_iter()
                .filter_map(|&st| {
                    if Instant::now() >= compact_cap {
                        return None;
                    }
                    let s = pack_n_single_strategy(
                        prep,
                        &protos,
                        &sheet_template,
                        final_n,
                        st,
                        compact_cap,
                    )?;
                    let mx = s.iter().map(|i| i.aabb.max_x).fold(0.0_f64, f64::max);
                    Some((mx, s))
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            {
                if best_mx + 1.0 < cur_mx {
                    best_sol = Some(tighter);
                }
            }
        }
    }

    best_sol
}

/// Fast constructive warm-start on an extended sheet `[0, ext_length] x [0, W]` for Stage 2 Sparrow strip compression.
pub(crate) fn solve_extended_constructive_seed(
    prep: &PreparedProblem,
    n_sets: usize,
    ext_length: f64,
    strategy: usize,
    abort_flag: &AtomicBool,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if n_sets == 0 || abort_flag.load(Ordering::Relaxed) || Instant::now() >= deadline {
        return None;
    }
    let sheet_template = BitsetSheet::new(ext_length, prep.problem.width);
    let protos = build_rotated_protos(prep, sheet_template.cell);
    if protos.iter().any(|p| p.is_empty()) || abort_flag.load(Ordering::Relaxed) {
        return None;
    }
    pack_n_single_strategy_len(
        prep,
        &protos,
        &sheet_template,
        ext_length,
        n_sets,
        strategy % 10,
        Some(abort_flag),
        deadline,
    )
}

/// Dedicated Mixed-Set Tail-Box & Large-Cavity Appender (ported from V9):
/// Delegates to continuous exact-contour Skyline BLF & macro-brick packer (`strip_pack::append_sets_skyline`).
pub fn try_append_sets_into_tail_and_cavities(
    prep: &PreparedProblem,
    cells: &[Vec<crate::solver::lattice::LatticeCell>],
    base_insts: &[PlacedInstance],
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    crate::solver::strip_pack::append_sets_skyline(prep, cells, base_insts, deadline)
}

#[inline]
fn instance_inside_sheet_len(
    cand: &PlacedInstance,
    prep: &PreparedProblem,
    sheet_len: f64,
    sheet_margin: f64,
) -> bool {
    let w = prep.problem.width;
    let ok_box = match &prep.problem.pieces[cand.spec_idx].shape {
        Shape::Polygon { .. } => {
            cand.aabb.min_x >= sheet_margin
                && cand.aabb.min_y >= sheet_margin
                && cand.aabb.max_x <= sheet_len - sheet_margin
                && cand.aabb.max_y <= w - sheet_margin
                && polygon_inside_sheet(&cand.world_poly, sheet_len, w, -sheet_margin)
        }
        Shape::Circle { radius } => {
            circle_inside_sheet(cand.world_center, *radius, sheet_len, w, -sheet_margin)
        }
    };
    if !ok_box {
        return false;
    }
    for dz in &prep.problem.constraints.defect_zones {
        let d = match &prep.problem.pieces[cand.spec_idx].shape {
            Shape::Polygon { .. } => polygon_polygon_dist(&cand.world_poly, dz),
            Shape::Circle { radius } => polygon_circle_dist(dz, cand.world_center, *radius),
        };
        if d < STAGE1_SAFE_GAP {
            return false;
        }
    }
    true
}

#[inline]
fn is_valid_placement_len(
    cand: &PlacedInstance,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    prep: &PreparedProblem,
    sheet_len: f64,
    sheet_margin: f64,
    min_gap: f64,
) -> bool {
    if !instance_inside_sheet_len(cand, prep, sheet_len, sheet_margin) {
        return false;
    }
    grid.query(cand.aabb.expanded(min_gap), usize::MAX, cands);
    for &nid in cands.iter() {
        if instances_violate_gap(cand, &placed[nid], prep, min_gap) {
            return false;
        }
    }
    true
}

fn try_pack_n_parallel(
    prep: &PreparedProblem,
    protos: &[Vec<RotatedProto>],
    sheet_template: &BitsetSheet,
    n_sets: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if n_sets == 0 || Instant::now() >= deadline {
        return None;
    }
    let strategies: [usize; 10] = [8, 9, 6, 7, 0, 1, 2, 3, 4, 5];
    if n_sets * prep.pieces_per_set <= 650 {
        strategies
            .par_iter()
            .filter_map(|&strat| {
                if Instant::now() >= deadline {
                    return None;
                }
                let sol =
                    pack_n_single_strategy(prep, protos, sheet_template, n_sets, strat, deadline)?;
                let mx = sol.iter().map(|i| i.aabb.max_x).fold(0.0_f64, f64::max);
                Some((mx, sol))
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .map(|(_, sol)| sol)
    } else {
        strategies.par_iter().find_map_any(|&strat| {
            if Instant::now() >= deadline {
                return None;
            }
            pack_n_single_strategy(prep, protos, sheet_template, n_sets, strat, deadline)
        })
    }
}

/// True Gravity Bracket-and-Bisect (`-x -> +-y -> -x`):
/// Walks outward in doubling steps (`18 -> 36 -> 72 -> 144 mm`) while valid so pieces NEVER stop floating
/// in mid-air, then bisects 7 times to lock exact `1.001 mm` contact, and tucks `-x` again into concave pockets!
#[allow(clippy::too_many_arguments)]
fn slide_pocket_tuck(
    rp: &RotatedProto,
    set_id: usize,
    valid_x0: f64,
    valid_y0: f64,
    max_y0: f64,
    flip_y: bool,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    prep: &PreparedProblem,
    sheet_len: f64,
    margin: f64,
) -> PlacedInstance {
    // 1. Bracket & bisect leftward (-x) up to 380+ mm into deep concave / tapered pockets
    let mut good_x = valid_x0;
    let mut bad_x = 0.0_f64;
    let mut found_bad_x = false;
    let mut step = 20.0_f64;
    for _ in 0..6 {
        let try_x = (good_x - step).max(0.0);
        let test = translate_instance(
            &rp.proto,
            set_id,
            Vec2::new(try_x + rp.off_x, valid_y0 + rp.off_y),
        );
        if is_valid_placement_len(
            &test,
            placed,
            grid,
            cands,
            prep,
            sheet_len,
            margin,
            STAGE1_SAFE_GAP,
        ) {
            good_x = try_x;
            if good_x <= 1e-6 {
                break;
            }
            step *= 1.85;
        } else {
            bad_x = try_x;
            found_bad_x = true;
            break;
        }
    }
    if found_bad_x {
        for _ in 0..7 {
            let mid_x = 0.5 * (bad_x + good_x);
            let test = translate_instance(
                &rp.proto,
                set_id,
                Vec2::new(mid_x + rp.off_x, valid_y0 + rp.off_y),
            );
            if is_valid_placement_len(
                &test,
                placed,
                grid,
                cands,
                prep,
                sheet_len,
                margin,
                STAGE1_SAFE_GAP,
            ) {
                good_x = mid_x;
            } else {
                bad_x = mid_x;
            }
        }
    }

    // 2. Bracket & bisect vertically (-y or +y) ALL THE WAY down/up to true obstacle or wall!
    let mut good_y = valid_y0;
    let wall_y = if flip_y { max_y0 } else { 0.0 };
    let mut bad_y = wall_y;
    let mut found_bad_y = false;
    let mut y_step = 24.0_f64;
    for _ in 0..6 {
        let try_y = if flip_y {
            (good_y + y_step).min(max_y0)
        } else {
            (good_y - y_step).max(0.0)
        };
        if (try_y - good_y).abs() <= 1e-6 {
            break;
        }
        let test = translate_instance(
            &rp.proto,
            set_id,
            Vec2::new(good_x + rp.off_x, try_y + rp.off_y),
        );
        if is_valid_placement_len(
            &test,
            placed,
            grid,
            cands,
            prep,
            sheet_len,
            margin,
            STAGE1_SAFE_GAP,
        ) {
            good_y = try_y;
            if (good_y - wall_y).abs() <= 1e-6 {
                break;
            }
            y_step *= 1.8;
        } else {
            bad_y = try_y;
            found_bad_y = true;
            break;
        }
    }
    if found_bad_y {
        for _ in 0..7 {
            let mid_y = 0.5 * (good_y + bad_y);
            let test = translate_instance(
                &rp.proto,
                set_id,
                Vec2::new(good_x + rp.off_x, mid_y + rp.off_y),
            );
            if is_valid_placement_len(
                &test,
                placed,
                grid,
                cands,
                prep,
                sheet_len,
                margin,
                STAGE1_SAFE_GAP,
            ) {
                good_y = mid_y;
            } else {
                bad_y = mid_y;
            }
        }
    }

    // 3. Deep second leftward pocket tuck (-x doubling up to 200+ mm) after settling vertically!
    if good_x > 1e-4 && (good_y - valid_y0).abs() > 0.2 {
        let mut bx = good_x;
        let mut found_bx = false;
        let mut step2 = 22.0_f64;
        for _ in 0..5 {
            let try_x = (good_x - step2).max(0.0);
            let test_bx = translate_instance(
                &rp.proto,
                set_id,
                Vec2::new(try_x + rp.off_x, good_y + rp.off_y),
            );
            if is_valid_placement_len(
                &test_bx,
                placed,
                grid,
                cands,
                prep,
                sheet_len,
                margin,
                STAGE1_SAFE_GAP,
            ) {
                good_x = try_x;
                if good_x <= 1e-6 {
                    break;
                }
                step2 *= 1.9;
            } else {
                bx = try_x;
                found_bx = true;
                break;
            }
        }
        if found_bx {
            for _ in 0..6 {
                let mid_x = 0.5 * (bx + good_x);
                let test = translate_instance(
                    &rp.proto,
                    set_id,
                    Vec2::new(mid_x + rp.off_x, good_y + rp.off_y),
                );
                if is_valid_placement_len(
                    &test,
                    placed,
                    grid,
                    cands,
                    prep,
                    sheet_len,
                    margin,
                    STAGE1_SAFE_GAP,
                ) {
                    good_x = mid_x;
                } else {
                    bx = mid_x;
                }
            }
        }
    }

    // 4. Diagonal 2D pocket settle along slanted seams (`(-x, -+y)`) for tapered garment panels
    if good_x > 0.5 && placed.len() <= 550 {
        let max_x0 = (sheet_len - rp.pw - 2.0 * (margin + 1e-6)).max(0.0);
        let dirs: [(f64, f64); 4] = if flip_y {
            [(-1.0, 0.55), (-0.707, 0.707), (-1.0, -0.55), (-0.707, -0.707)]
        } else {
            [(-1.0, -0.55), (-0.707, -0.707), (-1.0, 0.55), (-0.707, 0.707)]
        };
        for &(dx_u, dy_u) in &dirs {
            let mut step_d = 16.0_f64;
            for _ in 0..4 {
                let tx = (good_x + dx_u * step_d).clamp(0.0, max_x0);
                let ty = (good_y + dy_u * step_d).clamp(0.0, max_y0);
                if tx >= good_x - 0.12 {
                    step_d *= 0.5;
                    continue;
                }
                let test = translate_instance(
                    &rp.proto,
                    set_id,
                    Vec2::new(tx + rp.off_x, ty + rp.off_y),
                );
                if is_valid_placement_len(
                    &test,
                    placed,
                    grid,
                    cands,
                    prep,
                    sheet_len,
                    margin,
                    STAGE1_SAFE_GAP,
                ) {
                    good_x = tx;
                    good_y = ty;
                } else {
                    step_d *= 0.5;
                }
            }
        }
    }

    translate_instance(
        &rp.proto,
        set_id,
        Vec2::new(good_x + rp.off_x, good_y + rp.off_y),
    )
}

fn pack_n_single_strategy(
    prep: &PreparedProblem,
    protos: &[Vec<RotatedProto>],
    sheet_template: &BitsetSheet,
    n_sets: usize,
    strategy: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    pack_n_single_strategy_len(
        prep,
        protos,
        sheet_template,
        prep.problem.length,
        n_sets,
        strategy,
        None,
        deadline,
    )
}

/// Builds a 1D width-knapsack column-mixed placement sequence across `W = 1500 mm`:
/// Groups high-area structural panels/pairs into column batches whose combined heights fill `98%..99.9%`
/// of `W` (eliminating dead 140 mm top bands), while emitting `pocket_mate` guests right behind their hosts.
fn build_width_knapsack_order(
    prep: &PreparedProblem,
    protos: &[Vec<RotatedProto>],
    n_sets: usize,
    use_self_pairs: bool,
    variant: usize,
) -> Vec<(usize, usize)> {
    let n_specs = prep.pieces.len();
    let total = n_sets * prep.pieces_per_set;
    let mut queues: Vec<VecDeque<usize>> = (0..n_specs)
        .map(|s| {
            let q = prep.problem.pieces[s].quantity;
            let mut dq = VecDeque::with_capacity(q * n_sets);
            for sid in 1..=n_sets {
                for _ in 0..q {
                    dq.push_back(sid);
                }
            }
            dq
        })
        .collect();

    let mut guests_of: Vec<Vec<usize>> = vec![Vec::new(); n_specs];
    for (g_idx, pp) in prep.pieces.iter().enumerate() {
        if let Some(pm) = &pp.pocket_mate {
            guests_of[pm.host_spec].push(g_idx);
        }
    }

    fn emit_host_unit_rec(
        prep: &PreparedProblem,
        guests_of: &[Vec<usize>],
        s_idx: usize,
        count: usize,
        depth: usize,
        queues: &mut [VecDeque<usize>],
        out: &mut Vec<(usize, usize)>,
    ) {
        if depth > 8 {
            return;
        }
        let mut popped = 0usize;
        for _ in 0..count {
            if let Some(sid) = queues[s_idx].pop_front() {
                out.push((s_idx, sid));
                popped += 1;
            }
        }
        if popped > 0 {
            for &g_idx in &guests_of[s_idx] {
                let slots_per_host = prep.pieces[g_idx].pocket_slots.len().max(1);
                let want = popped * slots_per_host;
                emit_host_unit_rec(prep, guests_of, g_idx, want, depth + 1, queues, out);
            }
        }
    }
    let emit_host_unit = |s_idx: usize,
                          count: usize,
                          queues: &mut [VecDeque<usize>],
                          out: &mut Vec<(usize, usize)>| {
        emit_host_unit_rec(prep, &guests_of, s_idx, count, 0, queues, out);
    };

    let w = prep.problem.width;
    let gap = STAGE1_SAFE_GAP;
    let area_cut = (prep.problem.set_area() * 0.015).clamp(2200.0, 5500.0);
    let is_arc: Vec<bool> = (0..n_specs)
        .map(|s| crate::solver::lattice::detect_curved_arc_chord(prep, s).is_some())
        .collect();
    let mut struct_specs: Vec<usize> = (0..n_specs)
        .filter(|&s| {
            !is_arc[s]
                && prep.pieces[s].pocket_mate.is_none()
                && !protos[s].is_empty()
                && prep.pieces[s].area >= area_cut
        })
        .collect();
    // Slender trims/waistbands (`area < area_cut` but `max(pw, ph) >= 185 mm`) NEVER anchor primary columns,
    // only complete residual top bands (`w - used_h`) at the end of `extras`!
    let mut slender_completers: Vec<usize> = (0..n_specs)
        .filter(|&s| {
            !is_arc[s]
                && prep.pieces[s].pocket_mate.is_none()
                && !protos[s].is_empty()
                && prep.pieces[s].area < area_cut
                && protos[s][0].pw.max(protos[s][0].ph) >= 185.0
        })
        .collect();
    slender_completers
        .sort_by(|&a, &b| prep.pieces[b].area.partial_cmp(&prep.pieces[a].area).unwrap());
    struct_specs.sort_by(|&a, &b| {
        let ka = if variant.is_multiple_of(2) {
            protos[a][0].pw * 100.0 + prep.pieces[a].area * 0.02
        } else {
            prep.pieces[a].area
        };
        let kb = if variant.is_multiple_of(2) {
            protos[b][0].pw * 100.0 + prep.pieces[b].area * 0.02
        } else {
            prep.pieces[b].area
        };
        kb.partial_cmp(&ka).unwrap()
    });

    let unit_info = |s: usize, rem: usize| -> (usize, f64) {
        if use_self_pairs && rem >= 2 {
            if let Some(sp) = &prep.pieces[s].self_pair {
                if sp.efficiency_gain > 0.055 && sp.combined_aabb.height() <= w - 2.0 {
                    return (2, sp.combined_aabb.height());
                }
            }
        }
        let rp = &protos[s][0];
        (1, rp.ph.min(w - 2.0))
    };

    // Wave-interleaved mode (`variant >= 2`, used by strategies 6 & 7):
    // Packs structural columns in balanced waves of ~5 sets and immediately backfills that wave's fillers
    // so small pieces don't all get absorbed into `x < 2200` while starving the right half of the sheet!
    let mut filler_specs: Vec<usize> = (0..n_specs)
        .filter(|&s| {
            !is_arc[s]
                && !struct_specs.contains(&s)
                && !slender_completers.contains(&s)
                && prep.pieces[s].pocket_mate.is_none()
        })
        .collect();
    filler_specs.sort_by(|&a, &b| prep.pieces[b].area.partial_cmp(&prep.pieces[a].area).unwrap());
    let wave_cols = if variant >= 2 && n_sets >= 8 {
        ((n_sets / 4).max(3)) * 2
    } else {
        usize::MAX
    };

    let mut out = Vec::with_capacity(total);
    let mut col_idx = 0usize;
    while struct_specs.iter().any(|&s| !queues[s].is_empty()) {
        let non_empty: Vec<usize> = struct_specs
            .iter()
            .copied()
            .filter(|&s| !queues[s].is_empty())
            .collect();
        let anchor_pos = if (variant % 2 == 1) && non_empty.len() >= 2 && (col_idx % 3 == 2) {
            1
        } else {
            0
        };
        let s0 = non_empty[anchor_pos];
        let (q0, h0) = unit_info(s0, queues[s0].len());
        let avail0 = (queues[s0].len() / q0).max(1);
        let max_k = (((w + gap) / (h0 + gap)).floor() as usize).clamp(1, avail0);
        let min_k = max_k.saturating_sub(2).max(1);

        let mut best_col: Option<(f64, usize, Vec<(usize, usize, usize)>)> = None;
        for k in min_k..=max_k {
            let take0 = (k * q0).min(queues[s0].len());
            let mut used_h = (k as f64) * h0 + ((k.saturating_sub(1)) as f64) * gap;
            if used_h > w - 0.3 && k > 1 {
                continue;
            }
            let mut extras: Vec<(usize, usize, usize)> = Vec::new();
            for &sj in non_empty.iter().chain(slender_completers.iter()) {
                if sj == s0 || queues[sj].is_empty() {
                    continue;
                }
                let mut rem_j = queues[sj].len();
                let mut units_j = 0usize;
                let mut items_j = 0usize;
                while rem_j > 0 {
                    let (qj, hj) = unit_info(sj, rem_j);
                    if qj > rem_j || used_h + gap + hj > w - 0.4 {
                        break;
                    }
                    used_h += gap + hj;
                    rem_j -= qj;
                    units_j += 1;
                    items_j += qj;
                }
                if units_j > 0 {
                    extras.push((sj, units_j, items_j));
                }
            }
            // Maximize total width fill (`used_h`), breaking close ties (`<= 4 mm`) toward homogeneous columns
            let col_score = used_h + (k as f64) * 3.5;
            if best_col
                .as_ref()
                .is_none_or(|(bs, _, _)| col_score > *bs)
            {
                best_col = Some((col_score, take0, extras));
            }
        }

        if let Some((_, take0, extras)) = best_col {
            let mut left0 = take0;
            while left0 > 0 {
                let step = q0.min(left0);
                emit_host_unit(s0, step, &mut queues, &mut out);
                left0 -= step;
            }
            for (sj, _uj, mut items_j) in extras {
                let (qj, _) = unit_info(sj, items_j.max(2));
                while items_j > 0 {
                    let step = qj.min(items_j);
                    emit_host_unit(sj, step, &mut queues, &mut out);
                    items_j -= step;
                }
            }
        } else {
            emit_host_unit(s0, q0.min(queues[s0].len()), &mut queues, &mut out);
        }
        col_idx += 1;

        if wave_cols < usize::MAX && col_idx.is_multiple_of(wave_cols) {
            for &fs in &filler_specs {
                let burst = (prep.problem.pieces[fs].quantity * 4).max(2);
                for _ in 0..burst {
                    if let Some(sid) = queues[fs].pop_front() {
                        out.push((fs, sid));
                    } else {
                        break;
                    }
                }
            }
        }
    }

    // Append all remaining small fillers in descending area order
    let mut rem_specs: Vec<usize> = (0..n_specs).filter(|&s| !queues[s].is_empty()).collect();
    rem_specs.sort_by(|&a, &b| prep.pieces[b].area.partial_cmp(&prep.pieces[a].area).unwrap());
    for s in rem_specs {
        while let Some(sid) = queues[s].pop_front() {
            out.push((s, sid));
        }
    }
    debug_assert_eq!(out.len(), total);
    out
}

#[allow(clippy::too_many_arguments)]
fn pack_n_single_strategy_len(
    prep: &PreparedProblem,
    protos: &[Vec<RotatedProto>],
    sheet_template: &BitsetSheet,
    l: f64,
    n_sets: usize,
    strategy: usize,
    abort_flag: Option<&AtomicBool>,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    let total = n_sets * prep.pieces_per_set;
    let use_self_pairs = strategy >= 6 || (strategy % 4) != 3;
    let use_pocket_mates = strategy >= 6 || (strategy % 4) != 2;
    let mut items: Vec<(usize, usize)> = if strategy >= 8 {
        build_width_knapsack_order(prep, protos, n_sets, use_self_pairs, strategy - 8)
    } else if strategy >= 6 {
        build_width_knapsack_order(prep, protos, n_sets, use_self_pairs, strategy - 4)
    } else {
        let mut v = Vec::with_capacity(total);
        for sid in 1..=n_sets {
            for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
                for _ in 0..sp.quantity {
                    v.push((spec_idx, sid));
                }
            }
        }
        let mut nest_depth = vec![0usize; prep.pieces.len()];
        for s in 0..prep.pieces.len() {
            let mut d = 0usize;
            let mut cur = s;
            while let Some(pm) = &prep.pieces[cur].pocket_mate {
                d += 1;
                cur = pm.host_spec;
                if d > prep.pieces.len() {
                    break;
                }
            }
            nest_depth[s] = d;
        }
        v.sort_by(|&(sa, set_a), &(sb, set_b)| {
            let da = if use_pocket_mates { nest_depth[sa] } else { 0 };
            let db = if use_pocket_mates { nest_depth[sb] } else { 0 };
            let pa = &prep.pieces[sa];
            let pb = &prep.pieces[sb];
            let key = |p: &crate::solver::PreparedPiece, s_idx: usize, sid: usize| -> f64 {
                match strategy % 6 {
                    0 => p.area,
                    1 => p.bounding_radius * p.bounding_radius,
                    2 => p.area * 0.7 + p.bounding_radius * 45.0,
                    3 => {
                        let is_big = if p.area > 3500.0 { 1_000_000.0 } else { 0.0 };
                        is_big - ((sid / 2) as f64) * 5000.0 + p.area * 0.02
                    }
                    4 => {
                        let rp = &protos[s_idx][0];
                        rp.pw.max(rp.ph) * 120.0 + p.area * 0.02
                    }
                    _ => {
                        let rp = &protos[s_idx][0];
                        (rp.pw * rp.ph) + p.area * 0.35
                    }
                }
            };
            let ka = key(pa, sa, set_a);
            let kb = key(pb, sb, set_b);
            da.cmp(&db)
                .then_with(|| kb.partial_cmp(&ka).unwrap())
                .then_with(|| sa.cmp(&sb))
                .then_with(|| set_a.cmp(&set_b))
        });
        v
    };
    let _ = &mut items;

    let mut sheet = sheet_template.clone();
    let mut grid = SpatialIndex::new(l, prep.problem.width, 120.0, total + 4);
    let mut placed: Vec<PlacedInstance> = Vec::with_capacity(total);
    let mut cands = Vec::with_capacity(32);
    let mut flush_ys = Vec::with_capacity(12);
    let mut cand_ys: Vec<f64> = Vec::with_capacity(64);
    let mut shifted_buf: Vec<[u64; 4]> = Vec::with_capacity(128);
    // Stores `(anchor_world_pivot, anchor_max_x, anchor_used_partner_theta)`
    let mut open_pair_anchor: Vec<Option<(Vec2, f64, bool)>> = vec![None; prep.pieces.len()];
    // Indexed per `guest_spec`: `(host_center, host_theta, slot_idx)` so multi-cavity hosts
    // (stars/combs/U-frames) expose every cavity slot without clobbering other guests.
    let mut open_pocket_hosts: Vec<Vec<(Vec2, f64, usize)>> = vec![Vec::new(); prep.pieces.len()];
    let mut guests_of_host: Vec<Vec<usize>> = vec![Vec::new(); prep.pieces.len()];
    for (g_idx, g_pp) in prep.pieces.iter().enumerate() {
        if let Some(pm) = &g_pp.pocket_mate {
            guests_of_host[pm.host_spec].push(g_idx);
        }
    }
    let push_host_slots = |h_spec: usize,
                           h_center: Vec2,
                           h_theta: f64,
                           open_hosts: &mut [Vec<(Vec2, f64, usize)>]| {
        for &g_idx in &guests_of_host[h_spec] {
            let n_slots = prep.pieces[g_idx].pocket_slots.len().max(1);
            for s in 0..n_slots {
                open_hosts[g_idx].push((h_center, h_theta, s));
            }
        }
    };
    let mut cur_frontier_x = 0.0_f64;
    let mut rem_spec_counts: Vec<usize> = prep
        .problem
        .pieces
        .iter()
        .map(|p| p.quantity * n_sets)
        .collect();
    let continuous = matches!(
        prep.problem.constraints.rotation,
        crate::model::RotationPolicy::Continuous
    );

    let w = prep.problem.width;
    let margin = 1e-4;
    let max_angles = if total > 800 { 6 } else if total > 450 { 10 } else { 13 };
    // Negative `-0.03` on strategy 0 breaks x0=0 ties in favor of horizontal grain (preventing 90-deg vertical standing!)
    let base_alpha: f64 = if strategy == 8 || strategy == 6 {
        0.04
    } else if strategy == 9 || strategy == 7 {
        0.22
    } else if prep.n_max_strict >= 80 && strategy >= 2 {
        0.95
    } else {
        match strategy % 4 {
            0 => -0.03,
            1 => 0.35,
            2 => 0.12,
            _ => 0.88,
        }
    };

    let mut skip_next_item = false;
    for (ord_idx, &(spec_idx, set_id)) in items.iter().enumerate() {
        if skip_next_item {
            skip_next_item = false;
            continue;
        }
        let rem_including_this = rem_spec_counts[spec_idx];
        rem_spec_counts[spec_idx] = rem_spec_counts[spec_idx].saturating_sub(1);
        if (ord_idx & 7) == 0
            && (abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) || Instant::now() >= deadline)
        {
            return None;
        }
        let rot_list = &protos[spec_idx];
        let n_rot = rot_list.len();
        let try_rot = n_rot.min(max_angles);
        let flip_y = match strategy {
            0 | 6 | 8 | 9 => false,
            7 => (ord_idx % 6) >= 3,
            1 | 3 => (ord_idx % 2) == 1,
            2 | 5 => (set_id % 2) == 0,
            4 => (ord_idx % 4) >= 2,
            _ => (ord_idx % 3) == 1,
        };

        let mut best: Option<(f64, f64, usize, PlacedInstance)> = None;
        let mut deferred_atomic_pair: Option<(usize, PlacedInstance, usize, PlacedInstance)> = None;

        // 0. Asymmetric Pocket-Mate attempt (`Conv(Host) \ Host` cavity nesting)
        if use_pocket_mates {
            let pp_cur = &prep.pieces[spec_idx];
            if !pp_cur.pocket_slots.is_empty() || pp_cur.pocket_mate.is_some() {
                let hosts = &mut open_pocket_hosts[spec_idx];
                let mut matched: Option<(usize, Option<usize>, PlacedInstance)> = None;
                for (hi, &(h_center, h_theta, slot_idx)) in hosts.iter().enumerate() {
                    let pm = if slot_idx < pp_cur.pocket_slots.len() {
                        &pp_cur.pocket_slots[slot_idx]
                    } else if let Some(ref p0) = pp_cur.pocket_mate {
                        p0
                    } else {
                        continue;
                    };
                    let hd0 = (h_theta - pm.host_theta).abs().rem_euclid(std::f64::consts::TAU);
                    let cfg = if hd0 < 0.02 || (std::f64::consts::TAU - hd0) < 0.02 {
                        Some((pm.rel_offset, pm.guest_theta))
                    } else if continuous {
                        let d_theta = (h_theta - pm.host_theta).rem_euclid(std::f64::consts::TAU);
                        let (s, c) = d_theta.sin_cos();
                        let rot_off = Vec2::new(
                            c * pm.rel_offset.x - s * pm.rel_offset.y,
                            s * pm.rel_offset.x + c * pm.rel_offset.y,
                        );
                        let g_th = (pm.guest_theta + d_theta).rem_euclid(std::f64::consts::TAU);
                        Some((rot_off, g_th))
                    } else {
                        None
                    };
                    if let Some((rot_off, g_theta)) = cfg {
                        let target_piv = h_center + rot_off;
                        let g_r_opt = rot_list.iter().position(|rp| {
                            let gd = (rp.theta - g_theta).abs().rem_euclid(std::f64::consts::TAU);
                            gd < 0.025 || (std::f64::consts::TAU - gd) < 0.025
                        });
                        let test = if let Some(g_r_idx) = g_r_opt {
                            translate_instance(&rot_list[g_r_idx].proto, set_id, target_piv)
                        } else {
                            build_instance(
                                prep,
                                spec_idx,
                                set_id,
                                RigidTransform::around_pivot(g_theta, pp_cur.pivot, target_piv),
                            )
                        };
                        if is_valid_placement_len(
                            &test,
                            &placed,
                            &mut grid,
                            &mut cands,
                            prep,
                            l,
                            margin,
                            STAGE1_SAFE_GAP,
                        ) {
                            matched = Some((hi, g_r_opt, test));
                            break;
                        }
                    }
                }
                if let Some((hi, g_r_opt, chosen)) = matched {
                    hosts.swap_remove(hi);
                    // Transitive Russian-doll nesting: if this guest is also a concave host, expose its cavities!
                    push_host_slots(
                        spec_idx,
                        chosen.world_center,
                        chosen.tf.theta,
                        &mut open_pocket_hosts,
                    );
                    cur_frontier_x = cur_frontier_x.max(chosen.aabb.max_x);
                    if let Some(g_r_idx) = g_r_opt {
                        commit_constructive_piece(
                            &rot_list[g_r_idx],
                            chosen,
                            &mut sheet,
                            &mut grid,
                            &mut placed,
                        );
                    } else {
                        grid.upsert(placed.len(), chosen.aabb);
                        placed.push(chosen);
                    }
                    continue;
                }
            }
        }

        // 0b. Atomic 2-Piece Reciprocal Self-Pair Placement:
        // Places `(anchor + 180-deg partner)` simultaneously using their true combined height/width
        // so anchors NEVER jump into narrow single-piece cracks that strangle their partners!
        if use_self_pairs
            && open_pair_anchor[spec_idx].is_none()
            && ord_idx + 1 < items.len()
            && items[ord_idx + 1].0 == spec_idx
        {
            if let Some(tpl) = &prep.pieces[spec_idx].self_pair {
                let d_ab = (tpl.partner_theta - tpl.base_theta)
                    .abs()
                    .rem_euclid(std::f64::consts::TAU);
                let is_recip = d_ab > 0.02 && (std::f64::consts::TAU - d_ab) > 0.02;
                if is_recip && tpl.efficiency_gain > 0.045 {
                    let r_a_opt = rot_list.iter().position(|rp| {
                        let d = (rp.theta - tpl.base_theta)
                            .abs()
                            .rem_euclid(std::f64::consts::TAU);
                        d < 0.018 || (std::f64::consts::TAU - d) < 0.018
                    });
                    let r_b_opt = rot_list.iter().position(|rp| {
                        let d = (rp.theta - tpl.partner_theta)
                            .abs()
                            .rem_euclid(std::f64::consts::TAU);
                        d < 0.018 || (std::f64::consts::TAU - d) < 0.018
                    });
                    if let (Some(r_a), Some(r_b)) = (r_a_opt, r_b_opt) {
                        let rp_a = &rot_list[r_a];
                        let rp_b = &rot_list[r_b];
                        let set_id_b = items[ord_idx + 1].1;
                        let c_min_x = rp_a
                            .proto
                            .aabb
                            .min_x
                            .min(rp_b.proto.aabb.min_x + tpl.rel_offset.x);
                        let c_max_x = rp_a
                            .proto
                            .aabb
                            .max_x
                            .max(rp_b.proto.aabb.max_x + tpl.rel_offset.x);
                        let c_min_y = rp_a
                            .proto
                            .aabb
                            .min_y
                            .min(rp_b.proto.aabb.min_y + tpl.rel_offset.y);
                        let c_max_y = rp_a
                            .proto
                            .aabb
                            .max_y
                            .max(rp_b.proto.aabb.max_y + tpl.rel_offset.y);
                        let comb_w = (c_max_x - c_min_x).max(1.0);
                        let comb_h = (c_max_y - c_min_y).max(1.0);
                        let pad = margin + 1e-6;
                        if comb_h > rp_a.ph * 1.15
                            && comb_w + 2.0 * pad <= l
                            && comb_h + 2.0 * pad <= w
                            && rp_a.span_gx <= sheet.cols
                            && rp_a.span_gy <= sheet.rows
                        {
                            let c_off_x = -c_min_x + pad;
                            let c_off_y = -c_min_y + pad;
                            let max_x0 = (l - comb_w - 2.0 * pad).max(0.0);
                            let max_y0 = (w - comb_h - 2.0 * pad).max(0.0);
                            let target_lanes = if total > 600 { 16usize } else { 26usize };
                            let flush_tol =
                                ((max_y0 / (target_lanes.max(1) as f64)) * 0.85).max(42.0);
                            cand_ys.clear();
                            let push_py = |list: &mut Vec<f64>, val: f64, tol: f64| {
                                if val >= 0.0
                                    && val <= max_y0
                                    && !list.iter().any(|&e| (e - val).abs() <= tol)
                                {
                                    list.push(val);
                                }
                            };
                            push_py(&mut cand_ys, if flip_y { max_y0 } else { 0.0 }, 0.5);
                            if !placed.is_empty() {
                                let sf = placed.len().saturating_sub(20);
                                for inst in &placed[sf..] {
                                    push_py(
                                        &mut cand_ys,
                                        inst.aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4,
                                        2.5,
                                    );
                                    push_py(
                                        &mut cand_ys,
                                        inst.aabb.min_y - comb_h - STAGE1_SAFE_GAP - margin - 5e-4,
                                        2.5,
                                    );
                                    if cand_ys.len() >= 14 {
                                        break;
                                    }
                                }
                            }
                            for ys in 0..=target_lanes {
                                let raw_y = if max_y0 <= 1e-6 {
                                    0.0
                                } else {
                                    max_y0 * (ys as f64) / (target_lanes as f64)
                                };
                                let yg = if flip_y { max_y0 - raw_y } else { raw_y };
                                push_py(&mut cand_ys, yg, 3.0);
                            }

                            let max_gx_a = sheet.cols - rp_a.span_gx;
                            let max_gy_a = sheet.rows - rp_a.span_gy;
                            let a_dx_box = (c_off_x - rp_a.off_x).max(0.0);
                            let a_dy_box = (c_off_y - rp_a.off_y).max(0.0);
                            let mut best_pair_spot: Option<(f64, f64, f64, f64)> = None;

                            let pair_valid = |tx: f64,
                                              ty: f64,
                                              grid_ref: &mut SpatialIndex,
                                              c_buf: &mut Vec<usize>|
                             -> bool {
                                let pa = Vec2::new(tx + c_off_x, ty + c_off_y);
                                let pb = pa + tpl.rel_offset;
                                let ca = translate_instance(&rp_a.proto, set_id, pa);
                                if !is_valid_placement_len(
                                    &ca,
                                    &placed,
                                    grid_ref,
                                    c_buf,
                                    prep,
                                    l,
                                    margin,
                                    STAGE1_SAFE_GAP,
                                ) {
                                    return false;
                                }
                                let cb = translate_instance(&rp_b.proto, set_id_b, pb);
                                is_valid_placement_len(
                                    &cb,
                                    &placed,
                                    grid_ref,
                                    c_buf,
                                    prep,
                                    l,
                                    margin,
                                    STAGE1_SAFE_GAP,
                                )
                            };

                            for &y0_est in &cand_ys {
                                let gy_a = (((y0_est + a_dy_box) / sheet.cell).round() as usize)
                                    .min(max_gy_a);
                                preshift_into(&rp_a.strict_mask, gy_a, &mut shifted_buf);
                                let mut x0_est = 0.0_f64;
                                let mut found_xy: Option<(f64, f64)> = None;
                                for _ in 0..64 {
                                    if x0_est > max_x0 {
                                        break;
                                    }
                                    let mut gx_a = (((x0_est + a_dx_box) / sheet.cell).floor()
                                        as usize)
                                        .min(max_gx_a);
                                    while gx_a <= max_gx_a
                                        && !sheet.fits_preshifted(gx_a, &shifted_buf)
                                    {
                                        gx_a += 1;
                                    }
                                    if gx_a > max_gx_a {
                                        break;
                                    }
                                    let bit_x0 = (gx_a as f64) * sheet.cell - a_dx_box;
                                    if bit_x0 > x0_est {
                                        x0_est = bit_x0;
                                    }
                                    if x0_est > max_x0 {
                                        break;
                                    }
                                    let cur_bs = best_pair_spot
                                        .as_ref()
                                        .map(|s| s.0)
                                        .unwrap_or(f64::INFINITY);
                                    let eff_a: f64 = if x0_est > l - 560.0 {
                                        1.0
                                    } else {
                                        base_alpha.max(0.0)
                                    };
                                    if x0_est + eff_a * comb_w >= cur_bs + 36.0 {
                                        break;
                                    }
                                    let pa = Vec2::new(x0_est + c_off_x, y0_est + c_off_y);
                                    let pb = pa + tpl.rel_offset;
                                    let ca = translate_instance(&rp_a.proto, set_id, pa);
                                    let cb = translate_instance(&rp_b.proto, set_id_b, pb);
                                    if !instance_inside_sheet_len(&ca, prep, l, margin)
                                        || !instance_inside_sheet_len(&cb, prep, l, margin)
                                    {
                                        break;
                                    }
                                    let ubox = ca.aabb.union(cb.aabb).expanded(STAGE1_SAFE_GAP);
                                    grid.query(ubox, usize::MAX, &mut cands);
                                    flush_ys.clear();
                                    let mut jump_x: Option<f64> = None;
                                    for &nid in &cands {
                                        let hit_a = instances_violate_gap(
                                            &ca,
                                            &placed[nid],
                                            prep,
                                            STAGE1_SAFE_GAP,
                                        );
                                        let hit_b = instances_violate_gap(
                                            &cb,
                                            &placed[nid],
                                            prep,
                                            STAGE1_SAFE_GAP,
                                        );
                                        if hit_a || hit_b {
                                            let mut clr = 0.0_f64;
                                            if hit_a {
                                                clr = clr.max(chunk_pair_clear_dx(
                                                    &ca,
                                                    &placed[nid],
                                                    STAGE1_SAFE_GAP,
                                                ));
                                            }
                                            if hit_b {
                                                clr = clr.max(chunk_pair_clear_dx(
                                                    &cb,
                                                    &placed[nid],
                                                    STAGE1_SAFE_GAP,
                                                ));
                                            }
                                            let rx = x0_est + clr + 0.08;
                                            jump_x = Some(jump_x.map_or(rx, |c: f64| c.max(rx)));
                                            let yup = placed[nid].aabb.max_y + STAGE1_SAFE_GAP
                                                - margin
                                                + 5e-4;
                                            if yup >= 0.0
                                                && yup <= max_y0
                                                && (yup - y0_est).abs() <= flush_tol
                                            {
                                                flush_ys.push(yup);
                                            }
                                            let ydn = placed[nid].aabb.min_y
                                                - comb_h
                                                - STAGE1_SAFE_GAP
                                                - margin
                                                - 5e-4;
                                            if ydn >= 0.0
                                                && ydn <= max_y0
                                                && (ydn - y0_est).abs() <= flush_tol
                                            {
                                                flush_ys.push(ydn);
                                            }
                                        }
                                    }
                                    if let Some(nx) = jump_x {
                                        let mut snapped = None;
                                        for &fy in &flush_ys {
                                            if pair_valid(x0_est, fy, &mut grid, &mut cands) {
                                                snapped = Some((x0_est, fy));
                                                break;
                                            }
                                        }
                                        if let Some(sp) = snapped {
                                            found_xy = Some(sp);
                                            break;
                                        }
                                        x0_est = nx;
                                    } else {
                                        found_xy = Some((x0_est, y0_est));
                                        break;
                                    }
                                }
                                let Some((mut vx, vy)) = found_xy else {
                                    continue;
                                };
                                // Quick -x pair tuck before scoring
                                let mut lx = vx;
                                let mut hit_o = false;
                                let mut bs = 22.0_f64;
                                for _ in 0..3 {
                                    let tx = (vx - bs).max(0.0);
                                    if tx >= vx - 1e-4 {
                                        break;
                                    }
                                    if pair_valid(tx, vy, &mut grid, &mut cands) {
                                        vx = tx;
                                        bs *= 2.1;
                                    } else {
                                        lx = tx;
                                        hit_o = true;
                                        break;
                                    }
                                }
                                if hit_o {
                                    for _ in 0..3 {
                                        let mx = 0.5 * (lx + vx);
                                        if pair_valid(mx, vy, &mut grid, &mut cands) {
                                            vx = mx;
                                        } else {
                                            lx = mx;
                                        }
                                    }
                                }
                                let eff_a: f64 = if vx > l - 560.0 {
                                    1.0
                                } else {
                                    base_alpha.max(0.0)
                                };
                                let sx = vx + eff_a * comb_w;
                                let wy = if flip_y { (max_y0 - vy).abs() } else { vy };
                                if best_pair_spot
                                    .as_ref()
                                    .is_none_or(|(bx, by, _, _)| (sx, wy) < (*bx, *by))
                                {
                                    best_pair_spot = Some((sx, wy, vx, vy));
                                }
                            }

                            if let Some((_, _, mut gx, mut gy)) = best_pair_spot {
                                // Fine 3-axis `-x -> +-y -> -x` pair settle
                                let mut bx = (gx - 18.0).max(0.0);
                                for _ in 0..5 {
                                    let mx = 0.5 * (bx + gx);
                                    if pair_valid(mx, gy, &mut grid, &mut cands) {
                                        gx = mx;
                                    } else {
                                        bx = mx;
                                    }
                                }
                                let mut by = if flip_y { max_y0 } else { 0.0 };
                                let mut hit_y = false;
                                let mut ys = 22.0_f64;
                                for _ in 0..6 {
                                    let ty = if flip_y {
                                        (gy + ys).min(max_y0)
                                    } else {
                                        (gy - ys).max(0.0)
                                    };
                                    if (ty - gy).abs() <= 1e-5 {
                                        break;
                                    }
                                    if pair_valid(gx, ty, &mut grid, &mut cands) {
                                        gy = ty;
                                        ys *= 1.85;
                                    } else {
                                        by = ty;
                                        hit_y = true;
                                        break;
                                    }
                                }
                                if hit_y {
                                    for _ in 0..6 {
                                        let my = 0.5 * (by + gy);
                                        if pair_valid(gx, my, &mut grid, &mut cands) {
                                            gy = my;
                                        } else {
                                            by = my;
                                        }
                                    }
                                }
                                let mut bx2 = (gx - 28.0).max(0.0);
                                for _ in 0..5 {
                                    let mx = 0.5 * (bx2 + gx);
                                    if pair_valid(mx, gy, &mut grid, &mut cands) {
                                        gx = mx;
                                    } else {
                                        bx2 = mx;
                                    }
                                }
                                if pair_valid(gx, gy, &mut grid, &mut cands) {
                                    let pa = Vec2::new(gx + c_off_x, gy + c_off_y);
                                    let pb = pa + tpl.rel_offset;
                                    let inst_a = translate_instance(&rp_a.proto, set_id, pa);
                                    let inst_b = translate_instance(&rp_b.proto, set_id_b, pb);
                                    let pair_mx = inst_a.aabb.max_x.max(inst_b.aabb.max_x);
                                    // If this medium/small atomic pair would expand/sit at the right tail (`pair_mx > cur_frontier_x - 30`),
                                    // defer it briefly to check if a single rotated copy can drop into a deep interior hole instead!
                                    if cur_frontier_x > 1600.0
                                        && prep.pieces[spec_idx].area < 18_000.0
                                        && pair_mx > cur_frontier_x - 30.0
                                    {
                                        deferred_atomic_pair =
                                            Some((r_a, inst_a, r_b, inst_b));
                                    } else {
                                        if use_pocket_mates {
                                            push_host_slots(
                                                spec_idx,
                                                inst_a.world_center,
                                                rp_a.theta,
                                                &mut open_pocket_hosts,
                                            );
                                            push_host_slots(
                                                spec_idx,
                                                inst_b.world_center,
                                                rp_b.theta,
                                                &mut open_pocket_hosts,
                                            );
                                        }
                                        cur_frontier_x = cur_frontier_x.max(pair_mx);
                                        commit_constructive_piece(
                                            rp_a,
                                            inst_a,
                                            &mut sheet,
                                            &mut grid,
                                            &mut placed,
                                        );
                                        commit_constructive_piece(
                                            rp_b,
                                            inst_b,
                                            &mut sheet,
                                            &mut grid,
                                            &mut placed,
                                        );
                                        rem_spec_counts[spec_idx] =
                                            rem_spec_counts[spec_idx].saturating_sub(1);
                                        skip_next_item = true;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1. Exact Self-Pair Partner attempt (180-deg reciprocal OR 0-deg spoon-stacking chain)
        // Skip blind chaining at the right frontier for medium/slender fillers so they scan interior cavities first!
        if use_self_pairs
            && deferred_atomic_pair.is_none()
            && !(cur_frontier_x > 1600.0
                && prep.pieces[spec_idx].area < 18_000.0
                && open_pair_anchor[spec_idx]
                    .is_some_and(|(_, amx, _)| amx > cur_frontier_x - 100.0))
        {
            if let (Some(tpl), Some((anchor_piv, anchor_mx, anchor_was_partner))) =
                (&prep.pieces[spec_idx].self_pair, open_pair_anchor[spec_idx])
            {
                let is_parallel_0 = {
                    let d = (tpl.partner_theta - tpl.base_theta)
                        .abs()
                        .rem_euclid(std::f64::consts::TAU);
                    d < 0.015 || (std::f64::consts::TAU - d) < 0.015
                };
                let desired_theta = if is_parallel_0 || !anchor_was_partner {
                    tpl.partner_theta
                } else {
                    tpl.base_theta
                };
                if let Some(partner_r_idx) = rot_list.iter().position(|rp| {
                    let d = (rp.theta - desired_theta)
                        .abs()
                        .rem_euclid(std::f64::consts::TAU);
                    d < 0.018 || (std::f64::consts::TAU - d) < 0.018
                }) {
                    let rp = &rot_list[partner_r_idx];
                    let max_y0 = (w - rp.ph - 2.0 * margin).max(0.0);
                    // Exact rigid-pair offset rule:
                    // - 0-deg parallel pair is valid at both +rel_offset and -rel_offset
                    // - 180-deg asymmetric pair is ONLY valid at +rel_offset from base_theta (or -rel_offset from partner_theta)
                    let signs: &[f64] = if is_parallel_0 {
                        &[1.0, -1.0]
                    } else if !anchor_was_partner {
                        &[1.0]
                    } else {
                        &[-1.0]
                    };
                    let max_x0_p = (l - rp.pw - 2.0 * margin).max(0.0);
                    'sign_loop: for &sign in signs {
                        let base_piv = anchor_piv + tpl.rel_offset * sign;
                        let base_x0 = (base_piv.x - rp.off_x).clamp(0.0, max_x0_p);
                        let base_y0 = base_piv.y - rp.off_y;
                        if base_y0 < -2.0 || base_y0 > max_y0 + 2.0 {
                            continue;
                        }
                        for &dy_n in &[0.0_f64, 1.2, -1.2] {
                            let y0 = (base_y0 + dy_n).clamp(0.0, max_y0);
                            for &dx_n in &[0.0_f64, -4.5, -2.0, 1.5, 3.5, 6.5, 11.0] {
                                let x0 = (base_x0 + dx_n).clamp(0.0, max_x0_p);
                                let try_piv = Vec2::new(x0 + rp.off_x, y0 + rp.off_y);
                                let test = translate_instance(&rp.proto, set_id, try_piv);
                                if is_valid_placement_len(
                                    &test,
                                    &placed,
                                    &mut grid,
                                    &mut cands,
                                    prep,
                                    l,
                                    margin,
                                    STAGE1_SAFE_GAP,
                                ) {
                                    let wall_y = if flip_y {
                                        (max_y0 - (test.aabb.min_y - margin)).abs()
                                    } else {
                                        test.aabb.min_y
                                    };
                                    best = Some((
                                        test.aabb.max_x,
                                        wall_y,
                                        partner_r_idx,
                                        test,
                                    ));
                                    break 'sign_loop;
                                }
                            }
                        }
                    }
                    if let Some((b_mx, _, _, _)) = &best {
                        let max_pair_reach = tpl.combined_aabb.width() * 0.65 + 48.0;
                        if *b_mx <= anchor_mx + max_pair_reach {
                            let (chosen_mx, _, best_r_idx, chosen) = best.take().unwrap();
                            // Chain 0-deg spoon-stacking arcs continuously (`(((`, e.g. curved waistbands)!
                            open_pair_anchor[spec_idx] = if is_parallel_0 {
                                Some((chosen.world_center, chosen_mx, false))
                            } else {
                                None
                            };
                            if use_pocket_mates {
                                push_host_slots(
                                    spec_idx,
                                    chosen.world_center,
                                    rot_list[best_r_idx].theta,
                                    &mut open_pocket_hosts,
                                );
                            }
                            cur_frontier_x = cur_frontier_x.max(chosen_mx);
                            commit_constructive_piece(
                                &rot_list[best_r_idx],
                                chosen,
                                &mut sheet,
                                &mut grid,
                                &mut placed,
                            );
                            continue;
                        }
                        best = None;
                    }
                }
                // Clear blocked anchor so this piece becomes a fresh valid anchor for the next copy!
                open_pair_anchor[spec_idx] = None;
            }
        }

        // 2. Row-major fine [u64; 4] pre-shifted bitset scan (fast 3-step -x score per lane,
        // full 3-axis True Gravity pocket tuck ONCE on the winning candidate = 30x faster!)
        let mut best_cand: Option<(f64, f64, usize, f64, f64, f64)> = None;

        // When placing the anchor of a strong self-pair (and another copy remains), lock to the pair's base/partner orientations
        // so `x0 = 0` width bias never discards 180-deg / 0-deg interlocking!
        let force_pair_anchor = use_self_pairs
            && open_pair_anchor[spec_idx].is_none()
            && rem_including_this >= 2
            && prep.pieces[spec_idx]
                .self_pair
                .as_ref()
                .is_some_and(|sp| sp.efficiency_gain > 0.055);
        let prefer_top_partner_anchor = flip_y
            && continuous
            && n_rot >= 2
            && prep.pieces[spec_idx]
                .self_pair
                .as_ref()
                .is_some_and(|sp| {
                    sp.box_delta_min.y > 8.0
                        && sp.box_delta_min.x.abs() <= 8.0
                        && (sp.partner_theta - sp.base_theta).abs() > 0.02
                });
        let pair_rot_limit = if force_pair_anchor {
            1.min(try_rot)
        } else {
            try_rot
        };

        let mut ri = 0usize;
        let mut effective_rot_limit = pair_rot_limit;
        let mut unlocked_ortho_idx: Option<usize> = None;
        while ri < effective_rot_limit {
            let r_idx = if let Some(ortho) = unlocked_ortho_idx.take() {
                ortho
            } else if force_pair_anchor && ri == 0 {
                if prefer_top_partner_anchor { 1 % n_rot } else { 0 }
            } else if use_self_pairs && ri < 2 {
                ri % n_rot
            } else if ri == 0 {
                strategy % 4.min(n_rot)
            } else {
                (ri + strategy + (ord_idx % 2)) % n_rot
            };
            let rp = &rot_list[r_idx];
            if rp.span_gx > sheet.cols || rp.span_gy > sheet.rows {
                ri += 1;
                continue;
            }
            let max_gx = sheet.cols - rp.span_gx;
            let max_gy = sheet.rows - rp.span_gy;
            let pad = margin + 1e-6;
            let max_x0 = (l - rp.pw - 2.0 * pad).max(0.0);
            let max_y0 = (w - rp.ph - 2.0 * pad).max(0.0);

            let target_lanes = if total > 700 {
                if rp.ph < 58.0 { 25 } else { 18 }
            } else if total > 420 {
                26
            } else {
                36
            };
            let flush_snap_tol = ((max_y0 / (target_lanes.max(1) as f64)) * 0.85).max(42.0);
            let y_lanes = max_gy.min(target_lanes);

            // Build exact Frontier Contour Event Ys (resting flush contacts + concave shelves) + uniform lanes
            cand_ys.clear();
            let push_y_uniq = |list: &mut Vec<f64>, val: f64, tol: f64| {
                if val >= 0.0
                    && val <= max_y0
                    && !list.iter().any(|&e| (e - val).abs() <= tol)
                {
                    list.push(val);
                }
            };
            push_y_uniq(&mut cand_ys, if flip_y { max_y0 } else { 0.0 }, 0.5);
            if total <= 520 && !placed.is_empty() {
                let start_f = placed.len().saturating_sub(24);
                for inst in &placed[start_f..] {
                    let y_up = inst.aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4;
                    let y_dn = inst.aabb.min_y - rp.ph - STAGE1_SAFE_GAP - margin - 5e-4;
                    push_y_uniq(&mut cand_ys, y_up, 2.2);
                    push_y_uniq(&mut cand_ys, y_dn, 2.2);
                    let vp = &inst.world_poly;
                    let nv = vp.len();
                    if (4..=96).contains(&nv) && prep.pieces[inst.spec_idx].area >= 8000.0 {
                        let mut best_shelf: Option<(f64, f64)> = None;
                        for vi in 0..nv {
                            let prev = vp[(vi + nv - 1) % nv];
                            let cur = vp[vi];
                            let next = vp[(vi + 1) % nv];
                            let cross = (cur - prev).cross(next - cur);
                            if cross < -1e-2 {
                                let h_span = (cur.x - prev.x).abs() + (next.x - cur.x).abs();
                                if h_span > 35.0
                                    && best_shelf.as_ref().is_none_or(|(bs, _)| h_span > *bs)
                                {
                                    best_shelf = Some((h_span, cur.y));
                                }
                            }
                        }
                        if let Some((_, sy)) = best_shelf {
                            push_y_uniq(&mut cand_ys, sy + STAGE1_SAFE_GAP - margin + 5e-4, 2.5);
                            push_y_uniq(
                                &mut cand_ys,
                                sy - rp.ph - STAGE1_SAFE_GAP - margin - 5e-4,
                                2.5,
                            );
                        }
                    }
                    if cand_ys.len() >= 16 {
                        break;
                    }
                }
            }
            for ys in 0..=y_lanes {
                let raw_gy = if max_gy == 0 || y_lanes == 0 {
                    0
                } else {
                    (max_gy * ys) / y_lanes
                };
                let gy = if flip_y { max_gy - raw_gy } else { raw_gy };
                let y_grid = if max_gy == 0 || y_lanes == 0 {
                    0.0
                } else if gy == max_gy {
                    max_y0
                } else {
                    ((gy as f64) * sheet.cell).min(max_y0)
                };
                push_y_uniq(&mut cand_ys, y_grid, 2.8);
            }

            for &y0_est in &cand_ys {
                let gy = ((y0_est / sheet.cell).round() as usize).min(max_gy);

                preshift_into(&rp.strict_mask, gy, &mut shifted_buf);

                let mut gx = 0usize;
                let mut valid_spot: Option<(f64, f64)> = None;
                while gx <= max_gx {
                    let x0_est = ((gx as f64) * sheet.cell).min(max_x0);
                    let cur_best_score = best_cand.as_ref().map(|c| c.0).unwrap_or(f64::INFINITY);
                    let is_long_panel = rp.pw.max(rp.ph) > 240.0;
                    let eff_alpha: f64 = if x0_est > l - 560.0 {
                        1.0
                    } else if !is_long_panel && base_alpha < 0.25 {
                        0.85
                    } else {
                        base_alpha
                    };
                    let prune_slack = rp.pw * (1.0 - eff_alpha).max(0.0) + 32.0;
                    if x0_est + eff_alpha * rp.pw >= cur_best_score + prune_slack {
                        break;
                    }
                    if !sheet.fits_preshifted(gx, &shifted_buf) {
                        gx += 1;
                        continue;
                    }

                    let cand = translate_instance(
                        &rp.proto,
                        set_id,
                        Vec2::new(x0_est + rp.off_x, y0_est + rp.off_y),
                    );
                    grid.query(cand.aabb.expanded(STAGE1_SAFE_GAP), usize::MAX, &mut cands);
                    flush_ys.clear();
                    let mut jump_to_x: Option<f64> = None;
                    for &nid in &cands {
                        if instances_violate_gap(&cand, &placed[nid], prep, STAGE1_SAFE_GAP) {
                            let clear_dx =
                                chunk_pair_clear_dx(&cand, &placed[nid], STAGE1_SAFE_GAP);
                            let req_x = x0_est + clear_dx + 0.08;
                            jump_to_x = Some(jump_to_x.map_or(req_x, |cur: f64| cur.max(req_x)));

                            let y_up = placed[nid].aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4;
                            if y_up >= 0.0
                                && y_up <= max_y0
                                && (y_up - y0_est).abs() <= flush_snap_tol
                            {
                                flush_ys.push(y_up);
                            }
                            let y_dn =
                                placed[nid].aabb.min_y - rp.ph - STAGE1_SAFE_GAP - margin - 5e-4;
                            if y_dn >= 0.0
                                && y_dn <= max_y0
                                && (y_dn - y0_est).abs() <= flush_snap_tol
                            {
                                flush_ys.push(y_dn);
                            }
                        }
                    }

                    if let Some(nx) = jump_to_x {
                        let mut snapped = None;
                        for &fy in &flush_ys {
                            let f_cand = translate_instance(
                                &rp.proto,
                                set_id,
                                Vec2::new(x0_est + rp.off_x, fy + rp.off_y),
                            );
                            if is_valid_placement_len(
                                &f_cand,
                                &placed,
                                &mut grid,
                                &mut cands,
                                prep,
                                l,
                                margin,
                                STAGE1_SAFE_GAP,
                            ) {
                                snapped = Some((x0_est, fy));
                                break;
                            }
                        }
                        if let Some(sp) = snapped {
                            valid_spot = Some(sp);
                            break;
                        }
                        if nx > max_x0 {
                            break;
                        }
                        let cand2 = translate_instance(
                            &rp.proto,
                            set_id,
                            Vec2::new(nx + rp.off_x, y0_est + rp.off_y),
                        );
                        if is_valid_placement_len(
                            &cand2,
                            &placed,
                            &mut grid,
                            &mut cands,
                            prep,
                            l,
                            margin,
                            STAGE1_SAFE_GAP,
                        ) {
                            valid_spot = Some((nx, y0_est));
                            break;
                        }
                        gx = ((nx / sheet.cell).floor() as usize).max(gx + 1);
                    } else if instance_inside_sheet_len(&cand, prep, l, margin) {
                        valid_spot = Some((x0_est, y0_est));
                        break;
                    } else {
                        break;
                    }
                }

                let Some((mut vx, vy)) = valid_spot else {
                    continue;
                };

                // Deep doubling backward pocket walk on medium/large polygons; fast 24 mm tuck on >550 tiny pieces
                let mut lx = vx;
                let mut hit_obstacle = false;
                let back_steps = if total > 550 && rp.pw.max(rp.ph) < 130.0 {
                    1usize
                } else {
                    4usize
                };
                let mut back_step = 24.0_f64;
                for _ in 0..back_steps {
                    let try_x = (vx - back_step).max(0.0);
                    if try_x >= vx - 1e-4 {
                        break;
                    }
                    let test = translate_instance(
                        &rp.proto,
                        set_id,
                        Vec2::new(try_x + rp.off_x, vy + rp.off_y),
                    );
                    if is_valid_placement_len(
                        &test,
                        &placed,
                        &mut grid,
                        &mut cands,
                        prep,
                        l,
                        margin,
                        STAGE1_SAFE_GAP,
                    ) {
                        vx = try_x;
                        if vx <= 1e-4 {
                            break;
                        }
                        back_step *= 2.2;
                    } else {
                        lx = try_x;
                        hit_obstacle = true;
                        break;
                    }
                }
                if hit_obstacle {
                    for _ in 0..3 {
                        let mx = 0.5 * (lx + vx);
                        let test = translate_instance(
                            &rp.proto,
                            set_id,
                            Vec2::new(mx + rp.off_x, vy + rp.off_y),
                        );
                        if is_valid_placement_len(
                            &test,
                            &placed,
                            &mut grid,
                            &mut cands,
                            prep,
                            l,
                            margin,
                            STAGE1_SAFE_GAP,
                        ) {
                            vx = mx;
                        } else {
                            lx = mx;
                        }
                    }
                }

                let is_long_panel = rp.pw.max(rp.ph) > 240.0;
                let eff_alpha = if vx > l - 560.0 {
                    1.0
                } else if !is_long_panel && base_alpha < 0.25 {
                    0.85
                } else {
                    base_alpha
                };
                let rem_w = (w - rp.ph).max(0.0);
                let dead_band_pen =
                    if eff_alpha < 0.75 && rp.ph > 260.0 && rem_w > 45.0 && rem_w < 145.0 {
                        32.0
                    } else {
                        0.0
                    };
                let score_x = vx + eff_alpha * rp.pw + dead_band_pen;
                let wall_y = if flip_y { (max_y0 - vy).abs() } else { vy };
                if best_cand
                    .as_ref()
                    .is_none_or(|(bx, by, _, _, _, _)| (score_x, wall_y) < (*bx, *by))
                {
                    best_cand = Some((score_x, wall_y, r_idx, vx, vy, max_y0));
                }
            }
            // Fast 1-angle spillover unlock: if locking `ri == 0` pushes a medium/slender piece past 88% of `cur_frontier_x`,
            // test ONLY its single 90-deg perpendicular orientation (`ph > pw` or widest height change) to drop into tall interior gaps!
            if ri == 0
                && force_pair_anchor
                && n_rot >= 3
                && (best_cand.is_none()
                    || (cur_frontier_x > 1100.0
                        && prep.pieces[spec_idx].area < 20_000.0
                        && best_cand
                            .as_ref()
                            .is_some_and(|&(_, _, _, bvx, _, _)| bvx + rp.pw > cur_frontier_x * 0.88)))
            {
                if let Some((oidx, _)) = rot_list
                    .iter()
                    .enumerate()
                    .skip(1)
                    .max_by(|(_, a), (_, b)| (a.ph - a.pw).partial_cmp(&(b.ph - b.pw)).unwrap())
                {
                    unlocked_ortho_idx = Some(oidx);
                    effective_rot_limit = 2;
                }
            }
            ri += 1;
        }

        // 2b. Fine 6-12 mm Full-Bitset Cavity Rescue:
        // Triggered ONLY when coarse `y_lanes` missed all slots (`best_cand.is_none()`) OR pushed a
        // medium/slender piece (`< 18,000 mm^2`, e.g. waistbands/pockets) out to the right tail (`> cur_frontier_x - 40`).
        let needs_cavity_rescue = best_cand.is_none()
            || (cur_frontier_x > 1600.0
                && prep.pieces[spec_idx].area < 18_000.0
                && best_cand.as_ref().is_some_and(|&(_, _, r0, bvx, _, _)| {
                    bvx + rot_list[r0].pw > cur_frontier_x - 40.0
                }));
        if needs_cavity_rescue {
            let gy_step = if best_cand.is_none() { 1usize } else { 2usize };
            let rescue_rots = n_rot.min(if best_cand.is_none() { 8 } else { 4 });
            for r_idx in 0..rescue_rots {
                let rp = &rot_list[r_idx];
                if rp.span_gx > sheet.cols || rp.span_gy > sheet.rows {
                    continue;
                }
                let max_gx = sheet.cols - rp.span_gx;
                let max_gy = sheet.rows - rp.span_gy;
                let pad = margin + 1e-6;
                let max_x0 = (l - rp.pw - 2.0 * pad).max(0.0);
                let max_y0 = (w - rp.ph - 2.0 * pad).max(0.0);
                let gx_limit = if let Some(&(_, _, r0, bvx, _, _)) = best_cand.as_ref() {
                    let beat_x = (bvx + rot_list[r0].pw - rp.pw - 140.0).max(0.0);
                    if beat_x <= 20.0 {
                        continue;
                    }
                    ((beat_x / sheet.cell).floor() as usize).min(max_gx)
                } else {
                    max_gx
                };

                let mut gy = 0usize;
                while gy <= max_gy {
                    if (gy & 15) == 0
                        && (abort_flag.is_some_and(|f| f.load(Ordering::Relaxed))
                            || Instant::now() >= deadline)
                    {
                        return None;
                    }
                    let y0_est = ((gy as f64) * sheet.cell).min(max_y0);
                    preshift_into(&rp.strict_mask, gy, &mut shifted_buf);
                    let mut gx = 0usize;
                    while gx <= gx_limit {
                        if !sheet.fits_preshifted(gx, &shifted_buf) {
                            gx += 1;
                            continue;
                        }
                        let x0_est = ((gx as f64) * sheet.cell).min(max_x0);
                        let cand = translate_instance(
                            &rp.proto,
                            set_id,
                            Vec2::new(x0_est + rp.off_x, y0_est + rp.off_y),
                        );
                        grid.query(cand.aabb.expanded(STAGE1_SAFE_GAP), usize::MAX, &mut cands);
                        let mut jump_x: Option<f64> = None;
                        for &nid in &cands {
                            if instances_violate_gap(&cand, &placed[nid], prep, STAGE1_SAFE_GAP) {
                                let cdx = chunk_pair_clear_dx(&cand, &placed[nid], STAGE1_SAFE_GAP);
                                let rx = x0_est + cdx + 0.08;
                                jump_x = Some(jump_x.map_or(rx, |c: f64| c.max(rx)));
                            }
                        }
                        if let Some(nx) = jump_x {
                            gx = ((nx / sheet.cell).floor() as usize).max(gx + 1);
                        } else if instance_inside_sheet_len(&cand, prep, l, margin) {
                            let score_x = x0_est + 0.85 * rp.pw;
                            let wall_y = if flip_y { (max_y0 - y0_est).abs() } else { y0_est };
                            if best_cand
                                .as_ref()
                                .is_none_or(|(bx, by, _, _, _, _)| (score_x, wall_y) < (*bx, *by))
                            {
                                best_cand = Some((score_x, wall_y, r_idx, x0_est, y0_est, max_y0));
                            }
                            break;
                        } else {
                            break;
                        }
                    }
                    gy += gy_step;
                }
            }
        }

        // Run full 3-axis True Gravity pocket tuck ONCE on the winning candidate!
        if let Some((_, _, r_idx, vx, vy, max_y0)) = best_cand {
            let rp = &rot_list[r_idx];
            let final_inst = slide_pocket_tuck(
                rp, set_id, vx, vy, max_y0, flip_y, &placed, &mut grid, &mut cands, prep, l, margin,
            );
            if is_valid_placement_len(
                &final_inst,
                &placed,
                &mut grid,
                &mut cands,
                prep,
                l,
                margin,
                STAGE1_SAFE_GAP,
            ) {
                let final_vx = (final_inst.aabb.min_x - margin).max(0.0);
                let is_long_panel = rp.pw.max(rp.ph) > 240.0;
                let eff_alpha = if final_vx > l - 560.0 {
                    1.0
                } else if !is_long_panel && base_alpha < 0.25 {
                    0.85
                } else {
                    base_alpha
                };
                let score_x = final_vx + eff_alpha * rp.pw;
                let cur_y0 = (final_inst.aabb.min_y - margin).max(0.0);
                let wall_y = if flip_y {
                    (max_y0 - cur_y0).abs()
                } else {
                    cur_y0
                };
                if best
                    .as_ref()
                    .is_none_or(|(bx, by, _, _)| (score_x, wall_y) < (*bx, *by))
                {
                    best = Some((final_inst.aabb.max_x, wall_y, r_idx, final_inst));
                }
            }
        }

        // If a deferred atomic pair exists and single-piece cavity rescue did NOT find a deep interior hole
        // beating the pair's `max_x` by >= 160 mm, commit the compact 2-piece atomic pair at the frontier!
        if let Some((r_a, inst_a, r_b, inst_b)) = deferred_atomic_pair {
            let pair_mx = inst_a.aabb.max_x.max(inst_b.aabb.max_x);
            let single_beats_pair = best
                .as_ref()
                .is_some_and(|&(smx, _, _, _)| smx + 160.0 < pair_mx);
            if !single_beats_pair {
                let rp_a = &rot_list[r_a];
                let rp_b = &rot_list[r_b];
                if use_pocket_mates {
                    push_host_slots(
                        spec_idx,
                        inst_a.world_center,
                        rp_a.theta,
                        &mut open_pocket_hosts,
                    );
                    push_host_slots(
                        spec_idx,
                        inst_b.world_center,
                        rp_b.theta,
                        &mut open_pocket_hosts,
                    );
                }
                cur_frontier_x = cur_frontier_x.max(pair_mx);
                commit_constructive_piece(rp_a, inst_a, &mut sheet, &mut grid, &mut placed);
                commit_constructive_piece(rp_b, inst_b, &mut sheet, &mut grid, &mut placed);
                rem_spec_counts[spec_idx] = rem_spec_counts[spec_idx].saturating_sub(1);
                skip_next_item = true;
                continue;
            }
        }

        let Some((chosen_mx, _, best_r_idx, chosen)) = best else {
            return None;
        };

        if use_self_pairs {
            if let Some(tpl) = &prep.pieces[spec_idx].self_pair {
                let d_base = (rot_list[best_r_idx].theta - tpl.base_theta)
                    .abs()
                    .rem_euclid(std::f64::consts::TAU);
                let d_part = (rot_list[best_r_idx].theta - tpl.partner_theta)
                    .abs()
                    .rem_euclid(std::f64::consts::TAU);
                if d_base < 0.018 || (std::f64::consts::TAU - d_base) < 0.018 {
                    open_pair_anchor[spec_idx] = Some((chosen.world_center, chosen_mx, false));
                } else if continuous && (d_part < 0.018 || (std::f64::consts::TAU - d_part) < 0.018)
                {
                    open_pair_anchor[spec_idx] = Some((chosen.world_center, chosen_mx, true));
                }
            }
        }
        if use_pocket_mates {
            push_host_slots(
                spec_idx,
                chosen.world_center,
                rot_list[best_r_idx].theta,
                &mut open_pocket_hosts,
            );
        }
        cur_frontier_x = cur_frontier_x.max(chosen_mx);

        commit_constructive_piece(
            &rot_list[best_r_idx],
            chosen,
            &mut sheet,
            &mut grid,
            &mut placed,
        );
    }

    Some(placed)
}

#[inline]
fn commit_constructive_piece(
    rp: &RotatedProto,
    chosen: PlacedInstance,
    sheet: &mut BitsetSheet,
    grid: &mut SpatialIndex,
    placed: &mut Vec<PlacedInstance>,
) {
    let stamp_gx = ((chosen.aabb.min_x / sheet.cell).round().max(0.0)) as usize;
    let stamp_gy = ((chosen.aabb.min_y / sheet.cell).round().max(0.0)) as usize;
    if stamp_gx < sheet.cols && stamp_gy < sheet.rows {
        sheet.stamp(stamp_gx, stamp_gy, &rp.strict_mask);
    }
    grid.upsert(placed.len(), chosen.aabb);
    placed.push(chosen);
}
