//! V9 Continuous Exact-Contour Skyline Bottom-Left-Fill & Bidirectional Jostle Strip Packer (`strip_pack.rs`):
//! - Pre-docks curved arcs into nested `ArcStack` macro-bricks (raising bounding-box fill from ~32% to 74%-82%)
//! - Pre-docks chiral left/right garment panels (`PeerPairTemplate`) and 180-deg `SelfPair`s into high-fill bricks
//! - Places bricks in continuous `(x, y)` space via `SpatialIndex` + `EdgeChunk` jumps + exact bisection (no 6 mm bitset)
//! - Runs Bidirectional Left-Right Jostle oscillation + Simulated Annealing / Late-Acceptance over brick sequences

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::geom::distance::{
    circle_inside_sheet, polygon_circle_dist, polygon_inside_sheet, polygon_polygon_dist,
};
use crate::geom::{RigidTransform, Vec2};
use crate::model::{RotationPolicy, Shape};
use crate::solver::lattice::{detect_curved_arc_chord, LatticeCell};
use crate::solver::{
    build_instance, chunk_pair_clear_dx, instances_violate_gap, layout_used_max_x,
    translate_instance, PlacedInstance, PreparedProblem, STAGE1_SAFE_GAP,
};
use crate::spatial::SpatialIndex;

const SKY_BINS: usize = 150;
const PROF_BINS: usize = 16;

#[derive(Clone, Debug)]
pub(crate) struct BrickOrient {
    pub members: Vec<PlacedInstance>,
    pub w: f64,
    pub h: f64,
    pub left_prof: [f64; PROF_BINS],
    pub right_prof: [f64; PROF_BINS],
}

#[derive(Clone, Debug)]
pub(crate) struct MacroBrick {
    pub orients: Vec<BrickOrient>,
    pub solid_area: f64,
    pub fill: f64,
    pub max_dim: f64,
    pub min_w: f64,
    pub is_small: bool,
}

#[inline]
fn angle_allowed_sp(prep: &PreparedProblem, theta: f64) -> bool {
    match &prep.problem.constraints.rotation {
        RotationPolicy::Continuous => true,
        RotationPolicy::AllowedAnglesRad(angs) => angs.iter().any(|&a| {
            let d = (a - theta).abs().rem_euclid(TAU);
            d <= 1e-3 || (TAU - d) <= 1e-3
        }),
    }
}

#[inline]
fn inside_sheet_len(
    inst: &PlacedInstance,
    prep: &PreparedProblem,
    max_len: f64,
    margin: f64,
    safe_gap: f64,
) -> bool {
    let w = prep.problem.width;
    let ok = match &prep.problem.pieces[inst.spec_idx].shape {
        Shape::Polygon { .. } => {
            inst.aabb.min_x >= margin
                && inst.aabb.min_y >= margin
                && inst.aabb.max_x <= max_len - margin
                && inst.aabb.max_y <= w - margin
                && polygon_inside_sheet(&inst.world_poly, max_len, w, -margin)
        }
        Shape::Circle { radius } => {
            circle_inside_sheet(inst.world_center, *radius, max_len, w, -margin)
        }
    };
    if !ok {
        return false;
    }
    for dz in &prep.problem.constraints.defect_zones {
        let d = match &prep.problem.pieces[inst.spec_idx].shape {
            Shape::Polygon { .. } => polygon_polygon_dist(&inst.world_poly, dz),
            Shape::Circle { radius } => polygon_circle_dist(dz, inst.world_center, *radius),
        };
        if d < safe_gap {
            return false;
        }
    }
    true
}

#[inline]
fn chunk_pair_clear_neg_dx(cand: &PlacedInstance, obs: &PlacedInstance, min_gap: f64) -> f64 {
    let nc = cand.num_chunks as usize;
    let no = obs.num_chunks as usize;
    if nc > 0 && no > 0 {
        let mut req_dx = 0.0_f64;
        for co in &obs.edge_chunks[..no] {
            let oy0 = co.aabb.min_y - min_gap;
            let oy1 = co.aabb.max_y + min_gap;
            for cc in &cand.edge_chunks[..nc] {
                if cc.aabb.max_y < oy0 || cc.aabb.min_y > oy1 {
                    continue;
                }
                if cc.aabb.max_x + min_gap >= co.aabb.min_x
                    && cc.aabb.min_x <= co.aabb.max_x + min_gap
                {
                    let dx = cc.aabb.max_x - co.aabb.min_x + min_gap;
                    if dx > req_dx {
                        req_dx = dx;
                    }
                }
            }
        }
        if req_dx > 0.0 {
            return req_dx.max(0.25);
        }
    }
    (cand.aabb.max_x - obs.aabb.min_x + min_gap).max(0.25)
}

fn make_brick_orient(mut members: Vec<PlacedInstance>, sheet_w: f64, margin: f64) -> Option<BrickOrient> {
    if members.is_empty() {
        return None;
    }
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
    let w = (max_x - min_x).max(1e-3);
    let h = (max_y - min_y).max(1e-3);
    if h + 2.0 * margin > sheet_w {
        return None;
    }
    let shift = Vec2::new(-min_x, -min_y);
    for m in &mut members {
        *m = translate_instance(m, 0, shift);
    }

    let mut left_prof = [w; PROF_BINS];
    let mut right_prof = [0.0_f64; PROF_BINS];
    for m in &members {
        let nc = m.num_chunks as usize;
        if nc > 0 {
            for ch in &m.edge_chunks[..nc] {
                let b0 = (((ch.aabb.min_y / h) * (PROF_BINS as f64)).floor() as isize)
                    .clamp(0, PROF_BINS as isize - 1) as usize;
                let b1 = (((ch.aabb.max_y / h) * (PROF_BINS as f64)).floor() as isize)
                    .clamp(0, PROF_BINS as isize - 1) as usize;
                for b in b0..=b1 {
                    left_prof[b] = left_prof[b].min(ch.aabb.min_x);
                    right_prof[b] = right_prof[b].max(ch.aabb.max_x);
                }
            }
        } else {
            let b0 = (((m.aabb.min_y / h) * (PROF_BINS as f64)).floor() as isize)
                .clamp(0, PROF_BINS as isize - 1) as usize;
            let b1 = (((m.aabb.max_y / h) * (PROF_BINS as f64)).floor() as isize)
                .clamp(0, PROF_BINS as isize - 1) as usize;
            for b in b0..=b1 {
                left_prof[b] = left_prof[b].min(m.aabb.min_x);
                right_prof[b] = right_prof[b].max(m.aabb.max_x);
            }
        }
    }
    for b in 0..PROF_BINS {
        if left_prof[b] > right_prof[b] {
            left_prof[b] = 0.0;
            right_prof[b] = w;
        }
    }

    Some(BrickOrient {
        members,
        w,
        h,
        left_prof,
        right_prof,
    })
}

/// Rigidly rotates an entire multi-piece cluster around the origin by `rot_rad` (pure `SO(2)` rotation,
/// never mirroring) and normalizes it into a `BrickOrient` if every member angle is permitted and fits `W`.
fn rotate_cluster_orient(
    prep: &PreparedProblem,
    base_members: &[PlacedInstance],
    rot_rad: f64,
    sheet_w: f64,
    margin: f64,
) -> Option<BrickOrient> {
    let (s, c) = rot_rad.sin_cos();
    let mut rotated = Vec::with_capacity(base_members.len());
    for m in base_members {
        let new_theta = (m.tf.theta + rot_rad).rem_euclid(TAU);
        if !angle_allowed_sp(prep, new_theta) {
            return None;
        }
        let piv = prep.pieces[m.spec_idx].pivot;
        let world_piv = m.tf.apply(piv);
        let rot_piv = Vec2::new(c * world_piv.x - s * world_piv.y, s * world_piv.x + c * world_piv.y);
        let ntf = RigidTransform::around_pivot(new_theta, piv, rot_piv);
        rotated.push(build_instance(prep, m.spec_idx, 0, ntf));
    }
    make_brick_orient(rotated, sheet_w, margin)
}

fn finalize_macro_brick(prep: &PreparedProblem, mut orients: Vec<BrickOrient>) -> Option<MacroBrick> {
    if orients.is_empty() {
        return None;
    }
    let solid_area: f64 = orients[0]
        .members
        .iter()
        .map(|m| prep.pieces[m.spec_idx].area)
        .sum();
    // Deduplicate identical bounding dimensions & member angles
    let mut uniq: Vec<BrickOrient> = Vec::with_capacity(orients.len());
    for o in orients.drain(..) {
        let dup = uniq.iter().any(|u| {
            let dth = (u.members[0].tf.theta - o.members[0].tf.theta)
                .abs()
                .rem_euclid(TAU);
            (dth < 0.02 || (TAU - dth) < 0.02) && (u.w - o.w).abs() < 1.0 && (u.h - o.h).abs() < 1.0
        });
        if !dup {
            uniq.push(o);
        }
    }
    let best_box = uniq
        .iter()
        .map(|o| (o.w * o.h).max(1.0))
        .fold(f64::INFINITY, f64::min);
    let max_dim = uniq
        .iter()
        .map(|o| o.w.max(o.h))
        .fold(0.0_f64, f64::max);
    let min_w = uniq
        .iter()
        .map(|o| o.w)
        .fold(f64::INFINITY, f64::min);
    let is_small = solid_area < 9_000.0 && uniq[0].members.len() == 1;
    Some(MacroBrick {
        orients: uniq,
        solid_area,
        fill: (solid_area / best_box).min(1.0),
        max_dim,
        min_w,
        is_small,
    })
}

/// Builds a nested `m`-piece curved-arc `MacroBrick` (`(((((((` spoon stack rotated to its tightest MBR),
/// lifting curved collar/waistband bounding-box fill from ~32% to 72%-82%.
pub(crate) fn build_arc_stack_brick(
    prep: &PreparedProblem,
    spec_idx: usize,
    count: usize,
    safe_gap: f64,
) -> Option<MacroBrick> {
    if count < 2 {
        return None;
    }
    let chord_ang = detect_curved_arc_chord(prep, spec_idx)?;
    let pp = &prep.pieces[spec_idx];
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);

    let base_th = (FRAC_PI_2 - chord_ang).rem_euclid(TAU);
    if !angle_allowed_sp(prep, base_th) {
        return None;
    }
    let p0 = build_instance(
        prep,
        spec_idx,
        0,
        RigidTransform::around_pivot(base_th, pp.pivot, Vec2::ZERO),
    );
    let w0 = p0.aabb.width().max(1.0);
    let mut hi = w0 + safe_gap + 0.5;
    if instances_violate_gap(
        &p0,
        &translate_instance(&p0, 0, Vec2::new(hi, 0.0)),
        prep,
        safe_gap,
    ) {
        return None;
    }
    // Monotone coarse step down from `hi` toward `1.0` so concave arcs never tunnel past outer arc
    let mut last_good = hi;
    let mut first_bad = None;
    for k in 1..=20 {
        let t = hi - (hi - 1.0) * (k as f64 / 20.0);
        let p_shift = translate_instance(&p0, 0, Vec2::new(t, 0.0));
        if instances_violate_gap(&p0, &p_shift, prep, safe_gap) {
            first_bad = Some(t);
            break;
        }
        last_good = t;
    }
    if let Some(mut bad) = first_bad {
        let mut good = last_good;
        for _ in 0..13 {
            let mid = 0.5 * (bad + good);
            let p_shift = translate_instance(&p0, 0, Vec2::new(mid, 0.0));
            if instances_violate_gap(&p0, &p_shift, prep, safe_gap) {
                bad = mid;
            } else {
                good = mid;
            }
        }
        hi = good;
    } else {
        hi = last_good;
    }
    let dx_step = hi + 0.02;

    let mut stack = Vec::with_capacity(count);
    for i in 0..count {
        let cand = translate_instance(&p0, 0, Vec2::new((i as f64) * dx_step, 0.0));
        for prev in &stack {
            if instances_violate_gap(prev, &cand, prep, safe_gap) {
                return None;
            }
        }
        stack.push(cand);
    }

    let mut orients = Vec::with_capacity(6);
    if continuous {
        // Find minimum-area bounding box rotation of the entire `count`-arc spoon stack (10-deg coarse + 1.25-deg fine)
        let mut best_ang = 0.0_f64;
        let mut best_area = f64::INFINITY;
        for step in 0..18 {
            let ang = PI * (step as f64 / 18.0);
            if let Some(o) = rotate_cluster_orient(prep, &stack, ang, sheet_w * 4.0, margin) {
                let area = o.w * o.h;
                if area < best_area {
                    best_area = area;
                    best_ang = ang;
                }
            }
        }
        let coarse_best = best_ang;
        for fine in -4..=4isize {
            if fine == 0 {
                continue;
            }
            let ang = (coarse_best + (fine as f64) * 1.25_f64.to_radians()).rem_euclid(PI);
            if let Some(o) = rotate_cluster_orient(prep, &stack, ang, sheet_w * 4.0, margin) {
                let area = o.w * o.h;
                if area < best_area {
                    best_area = area;
                    best_ang = ang;
                }
            }
        }
        for k in 0..4 {
            let ang = best_ang + (k as f64) * FRAC_PI_2;
            if let Some(o) = rotate_cluster_orient(prep, &stack, ang, sheet_w, margin) {
                orients.push(o);
            }
        }
    }
    for k in 0..4 {
        let ang = (k as f64) * FRAC_PI_2;
        if let Some(o) = rotate_cluster_orient(prep, &stack, ang, sheet_w, margin) {
            orients.push(o);
        }
    }
    finalize_macro_brick(prep, orients)
}

fn build_peer_pair_brick(
    prep: &PreparedProblem,
    pair_idx: usize,
    safe_gap: f64,
) -> Option<MacroBrick> {
    let pp = &prep.peer_pairs[pair_idx];
    let pa = &prep.pieces[pp.spec_a];
    let pb = &prep.pieces[pp.spec_b];
    let ia = build_instance(
        prep,
        pp.spec_a,
        0,
        RigidTransform::around_pivot(pp.theta_a, pa.pivot, Vec2::ZERO),
    );
    let ib = build_instance(
        prep,
        pp.spec_b,
        0,
        RigidTransform::around_pivot(pp.theta_b, pb.pivot, pp.offset_b),
    );
    if instances_violate_gap(&ia, &ib, prep, safe_gap) {
        return None;
    }
    let base = [ia, ib];
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let mut orients = Vec::with_capacity(4);
    for k in 0..4 {
        if let Some(o) = rotate_cluster_orient(prep, &base, (k as f64) * FRAC_PI_2, sheet_w, margin)
        {
            orients.push(o);
        }
    }
    finalize_macro_brick(prep, orients)
}

fn build_self_pair_brick(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    spec_idx: usize,
    rem: &mut [usize],
    allow_co_guest: bool,
    safe_gap: f64,
) -> Option<MacroBrick> {
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let mut base_members: Option<Vec<PlacedInstance>> = None;
    let mut best_fill = 0.0_f64;

    let _ = (rem, allow_co_guest);
    if spec_idx < cells.len() {
        for c in cells[spec_idx].iter().take(6) {
            if c.members.len() == 2
                && c.members[0].spec_idx == spec_idx
                && c.members[1].spec_idx == spec_idx
                && !instances_violate_gap(&c.members[0], &c.members[1], prep, safe_gap)
            {
                let m = c.members.clone();
                let box_a = m.iter().fold(m[0].aabb, |acc, x| acc.union(x.aabb));
                let solid: f64 = m.iter().map(|x| prep.pieces[x.spec_idx].area).sum();
                let fill = solid / (box_a.width() * box_a.height()).max(1.0);
                if fill > best_fill {
                    best_fill = fill;
                    base_members = Some(m);
                }
            }
        }
    }

    if base_members.is_none() {
        if let Some(sp) = &prep.pieces[spec_idx].self_pair {
            let piv = prep.pieces[spec_idx].pivot;
            let ia = build_instance(
                prep,
                spec_idx,
                0,
                RigidTransform::around_pivot(sp.base_theta, piv, Vec2::ZERO),
            );
            let ib = build_instance(
                prep,
                spec_idx,
                0,
                RigidTransform::around_pivot(sp.partner_theta, piv, sp.rel_offset),
            );
            if !instances_violate_gap(&ia, &ib, prep, safe_gap) {
                base_members = Some(vec![ia, ib]);
            }
        }
    }

    let base = base_members?;
    let mut orients = Vec::with_capacity(4);
    for k in 0..4 {
        if let Some(o) = rotate_cluster_orient(prep, &base, (k as f64) * FRAC_PI_2, sheet_w, margin)
        {
            orients.push(o);
        }
    }
    finalize_macro_brick(prep, orients)
}

fn build_singleton_brick(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    spec_idx: usize,
) -> Option<MacroBrick> {
    let pp = &prep.pieces[spec_idx];
    let sheet_w = prep.problem.width;
    let sheet_l = prep.problem.length;
    let margin = 1e-4;
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let is_circle = matches!(prep.problem.pieces[spec_idx].shape, Shape::Circle { .. });

    let mut angles: Vec<f64> = Vec::with_capacity(10);
    let push_a = |list: &mut Vec<f64>, a: f64| {
        let t = a.rem_euclid(TAU);
        if angle_allowed_sp(prep, t)
            && !list.iter().any(|&b| {
                let d = (b - t).abs().rem_euclid(TAU);
                d < 0.018 || (TAU - d) < 0.018
            })
        {
            list.push(t);
        }
    };

    if is_circle {
        push_a(&mut angles, 0.0);
    } else {
        for &a in pp.candidate_angles.iter().take(6) {
            push_a(&mut angles, a);
        }
        if spec_idx < cells.len() {
            for c in cells[spec_idx].iter().take(4) {
                for m in &c.members {
                    if m.spec_idx == spec_idx {
                        push_a(&mut angles, m.tf.theta);
                        if continuous {
                            push_a(&mut angles, m.tf.theta + FRAC_PI_2);
                        }
                    }
                }
            }
        }
        if let Some(sp) = &pp.self_pair {
            push_a(&mut angles, sp.base_theta);
            push_a(&mut angles, sp.partner_theta);
            if continuous {
                push_a(&mut angles, sp.base_theta + FRAC_PI_2);
                push_a(&mut angles, sp.partner_theta + FRAC_PI_2);
            }
        }
        angles.truncate(8);
    }

    let mut orients = Vec::with_capacity(angles.len());
    for th in angles {
        let inst = build_instance(
            prep,
            spec_idx,
            0,
            RigidTransform::around_pivot(th, pp.pivot, Vec2::ZERO),
        );
        if inst.aabb.width() + 2.0 * margin <= sheet_l * 1.25 {
            if let Some(o) = make_brick_orient(vec![inst], sheet_w, margin) {
                orients.push(o);
            }
        }
    }
    finalize_macro_brick(prep, orients)
}

fn build_pocket_host_brick(
    prep: &PreparedProblem,
    host_idx: usize,
    rem: &mut [usize],
    safe_gap: f64,
) -> Option<MacroBrick> {
    if rem[host_idx] == 0 {
        return None;
    }
    let hp = &prep.pieces[host_idx];
    if hp.clean_poly.is_empty() {
        return None;
    }
    // Find first direct guest matching `host_idx`
    let first_pm = (0..prep.pieces.len()).find_map(|g| {
        if rem[g] == 0 {
            return None;
        }
        let pm = prep.pieces[g].pocket_mate.as_ref()?;
        if pm.host_spec == host_idx {
            Some(pm.clone())
        } else {
            None
        }
    })?;

    let host_inst = build_instance(
        prep,
        host_idx,
        0,
        RigidTransform::around_pivot(first_pm.host_theta, hp.pivot, Vec2::ZERO),
    );
    let mut members: Vec<PlacedInstance> = vec![host_inst];
    let mut used_counts: Vec<(usize, usize)> = vec![(host_idx, 1)];

    for g in 0..prep.pieces.len() {
        if g == host_idx || rem[g] == 0 {
            continue;
        }
        let Some(pm0) = &prep.pieces[g].pocket_mate else {
            continue;
        };
        if pm0.host_spec != host_idx {
            continue;
        }
        let gp = &prep.pieces[g];
        let slots = if !gp.pocket_slots.is_empty() {
            &gp.pocket_slots[..]
        } else {
            std::slice::from_ref(pm0)
        };
        let mut g_added = 0usize;
        for pm in slots {
            if g_added >= rem[g] || members.len() >= 6 {
                break;
            }
            let dth = (pm.host_theta - first_pm.host_theta)
                .abs()
                .rem_euclid(TAU);
            if dth > 0.03 && (TAU - dth) > 0.03 {
                continue;
            }
            let cand = build_instance(
                prep,
                g,
                0,
                RigidTransform::around_pivot(pm.guest_theta, gp.pivot, pm.rel_offset),
            );
            if members
                .iter()
                .all(|m| !instances_violate_gap(m, &cand, prep, safe_gap))
            {
                members.push(cand);
                g_added += 1;
            }
        }
        if g_added > 0 {
            used_counts.push((g, g_added));
        }
    }

    if used_counts.len() < 2 {
        return None;
    }
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let mut orients = Vec::with_capacity(4);
    for k in 0..4 {
        if let Some(o) = rotate_cluster_orient(prep, &members, (k as f64) * FRAC_PI_2, sheet_w, margin)
        {
            orients.push(o);
        }
    }
    let brick = finalize_macro_brick(prep, orients)?;
    for (sp, cnt) in used_counts {
        rem[sp] -= cnt;
    }
    Some(brick)
}

/// Decomposes a per-spec demand vector `demand[0..M]` into high-density `MacroBrick`s:
/// - `mode == 0`: `ArcStack` -> `PocketHost` -> Chiral `PeerPair` -> `180° SelfPair` -> `Single`
/// - `mode == 1`: `ArcStack` -> `PocketHost` -> `180° SelfPair` -> Chiral `PeerPair` -> `Single`
/// - `mode == 2`: `ArcStack` -> Pure `Single`s (maximum fine-grained pocket flexibility)
/// - `mode == 3`: Pure unbundled `Single`s (every piece independent, for tail-box & cavity filling)
pub(crate) fn decompose_demand_into_bricks(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    demand: &[usize],
    mode: usize,
    safe_gap: f64,
) -> Vec<MacroBrick> {
    let mut rem = demand.to_vec();
    let mut bricks: Vec<MacroBrick> = Vec::new();
    let singleton_cache: Vec<Option<MacroBrick>> = (0..prep.pieces.len())
        .map(|s| {
            if rem[s] > 0 {
                build_singleton_brick(prep, cells, s)
            } else {
                None
            }
        })
        .collect();

    if mode < 3 {
        // 1. Bundle curved collars/waistbands (`fill < 0.45`) into compact nested spoon stacks (`3..=6` arcs)
        for s in 0..prep.pieces.len() {
            while rem[s] >= 3 {
                let chunk = if rem[s] >= 10 {
                    6
                } else if rem[s] >= 8 {
                    4
                } else {
                    rem[s].min(6)
                };
                if let Some(arc_b) = build_arc_stack_brick(prep, s, chunk, safe_gap) {
                    bricks.push(arc_b);
                    rem[s] -= chunk;
                } else {
                    break;
                }
            }
        }
    }

    if mode == 0 {
        // Chiral PeerPair first (`piece1 + piece13`, left/right garment mates!)
        for pidx in 0..prep.peer_pairs.len() {
            let sa = prep.peer_pairs[pidx].spec_a;
            let sb = prep.peer_pairs[pidx].spec_b;
            let pairs = rem[sa].min(rem[sb]);
            if pairs > 0 {
                if let Some(pb) = build_peer_pair_brick(prep, pidx, safe_gap) {
                    for _ in 0..pairs {
                        bricks.push(pb.clone());
                    }
                    rem[sa] -= pairs;
                    rem[sb] -= pairs;
                }
            }
        }
    }

    if mode < 2 {
        // 180-deg SelfPair bricks
        let mut order: Vec<usize> = (0..prep.pieces.len()).filter(|&s| rem[s] >= 2).collect();
        order.sort_by(|&a, &b| prep.pieces[b].area.total_cmp(&prep.pieces[a].area));
        for s in order {
            while rem[s] >= 2 {
                if let Some(sb) = build_self_pair_brick(prep, cells, s, &mut rem, true, safe_gap) {
                    rem[s] -= 2;
                    bricks.push(sb);
                } else {
                    break;
                }
            }
        }
    }

    if mode == 1 {
        // Pair up odd `1` remainders across distinct chiral/complementary panels!
        for pidx in 0..prep.peer_pairs.len() {
            let sa = prep.peer_pairs[pidx].spec_a;
            let sb = prep.peer_pairs[pidx].spec_b;
            let pairs = rem[sa].min(rem[sb]);
            if pairs > 0 {
                if let Some(pb) = build_peer_pair_brick(prep, pidx, safe_gap) {
                    for _ in 0..pairs {
                        bricks.push(pb.clone());
                    }
                    rem[sa] -= pairs;
                    rem[sb] -= pairs;
                }
            }
        }
    }

    if mode == 4 {
        // Pre-dock remaining concave pocket mates (`Conv(Host) \ Host`) into zero-area composite bricks
        let mut hosts: Vec<usize> = (0..prep.pieces.len()).filter(|&s| rem[s] > 0).collect();
        hosts.sort_by(|&a, &b| prep.pieces[b].area.total_cmp(&prep.pieces[a].area));
        for h in hosts {
            while rem[h] > 0 {
                if let Some(pb) = build_pocket_host_brick(prep, h, &mut rem, safe_gap) {
                    bricks.push(pb);
                } else {
                    break;
                }
            }
        }
    }

    // Remaining singletons
    for s in 0..prep.pieces.len() {
        if rem[s] > 0 {
            if let Some(ref sb) = singleton_cache[s] {
                for _ in 0..rem[s] {
                    bricks.push(sb.clone());
                }
            }
        }
    }

    bricks
}

fn update_skyline_left(skyline_x: &mut [f64; SKY_BINS], inst: &PlacedInstance, sheet_w: f64) {
    let bin_h = (sheet_w / (SKY_BINS as f64)).max(1.0);
    let nc = inst.num_chunks as usize;
    if nc > 0 {
        for ch in &inst.edge_chunks[..nc] {
            let b0 = ((ch.aabb.min_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            let b1 = ((ch.aabb.max_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            for slot in &mut skyline_x[b0..=b1] {
                if ch.aabb.max_x > *slot {
                    *slot = ch.aabb.max_x;
                }
            }
        }
    } else {
        let b0 = ((inst.aabb.min_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
            as usize;
        let b1 = ((inst.aabb.max_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
            as usize;
        for slot in &mut skyline_x[b0..=b1] {
            if inst.aabb.max_x > *slot {
                *slot = inst.aabb.max_x;
            }
        }
    }
}

fn update_skyline_right(skyline_x: &mut [f64; SKY_BINS], inst: &PlacedInstance, sheet_w: f64) {
    let bin_h = (sheet_w / (SKY_BINS as f64)).max(1.0);
    let nc = inst.num_chunks as usize;
    if nc > 0 {
        for ch in &inst.edge_chunks[..nc] {
            let b0 = ((ch.aabb.min_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            let b1 = ((ch.aabb.max_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            for slot in &mut skyline_x[b0..=b1] {
                if ch.aabb.min_x < *slot {
                    *slot = ch.aabb.min_x;
                }
            }
        }
    } else {
        let b0 = ((inst.aabb.min_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
            as usize;
        let b1 = ((inst.aabb.max_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
            as usize;
        for slot in &mut skyline_x[b0..=b1] {
            if inst.aabb.min_x < *slot {
                *slot = inst.aabb.min_x;
            }
        }
    }
}

fn collect_skyline_y_anchors(
    skyline_x: &[f64; SKY_BINS],
    bh: f64,
    sheet_w: f64,
    margin: f64,
    safe_gap: f64,
    flip_y: bool,
    out_ys: &mut Vec<f64>,
) {
    out_ys.clear();
    let max_y = (sheet_w - margin - bh).max(margin);
    let push_y = |list: &mut Vec<f64>, y: f64| {
        if y >= margin - 1e-6
            && y <= max_y + 1e-6
            && !list.iter().any(|&e| (e - y).abs() < 3.5)
        {
            list.push(y.clamp(margin, max_y));
        }
    };

    if flip_y {
        push_y(out_ys, max_y);
        push_y(out_ys, margin);
    } else {
        push_y(out_ys, margin);
        push_y(out_ys, max_y);
    }

    let bin_h = sheet_w / (SKY_BINS as f64);
    for b in 1..SKY_BINS {
        if (skyline_x[b] - skyline_x[b - 1]).abs() > 5.5 {
            let y_edge = (b as f64) * bin_h;
            push_y(out_ys, y_edge + safe_gap);
            push_y(out_ys, y_edge - safe_gap - bh);
            if out_ys.len() >= 18 {
                break;
            }
        }
    }

    let steps = 7usize;
    for k in 1..steps {
        let frac = if flip_y {
            1.0 - (k as f64 / steps as f64)
        } else {
            k as f64 / steps as f64
        };
        push_y(out_ys, margin + frac * (max_y - margin));
    }
    out_ys.truncate(24);
}

#[inline]
fn orient_clear_at(
    prep: &PreparedProblem,
    orient: &BrickOrient,
    delta: Vec2,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    max_len: f64,
    margin: f64,
    safe_gap: f64,
) -> Result<(), f64> {
    let mut jump = 0.0_f64;
    for m in &orient.members {
        let cand = translate_instance(m, 0, delta);
        if !inside_sheet_len(&cand, prep, max_len, margin, safe_gap) {
            return Err((max_len + 10.0).max(1.0));
        }
        grid.query(cand.aabb.expanded(safe_gap), usize::MAX, cands);
        for &oid in cands.iter() {
            if instances_violate_gap(&cand, &placed[oid], prep, safe_gap) {
                let dx = chunk_pair_clear_dx(&cand, &placed[oid], safe_gap);
                if dx > jump {
                    jump = dx;
                }
            }
        }
    }
    if jump > 0.0 {
        Err(jump)
    } else {
        Ok(())
    }
}

#[inline]
fn orient_clear_at_right(
    prep: &PreparedProblem,
    orient: &BrickOrient,
    delta: Vec2,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    max_len: f64,
    margin: f64,
    safe_gap: f64,
) -> Result<(), f64> {
    let mut jump = 0.0_f64;
    for m in &orient.members {
        let cand = translate_instance(m, 0, delta);
        if !inside_sheet_len(&cand, prep, max_len, margin, safe_gap) {
            return Err((max_len + 10.0).max(1.0));
        }
        grid.query(cand.aabb.expanded(safe_gap), usize::MAX, cands);
        for &oid in cands.iter() {
            if instances_violate_gap(&cand, &placed[oid], prep, safe_gap) {
                let dx = chunk_pair_clear_neg_dx(&cand, &placed[oid], safe_gap);
                if dx > jump {
                    jump = dx;
                }
            }
        }
    }
    if jump > 0.0 {
        Err(jump)
    } else {
        Ok(())
    }
}

/// Places a single `MacroBrick` under Left-Gravity (`-x` toward `x_floor`, then `±y` corner settle, then `-x`)
/// minimizing Skyline envelope expansion and trapped inter-piece voids.
#[allow(clippy::too_many_arguments)]
fn place_brick_left_gravity(
    prep: &PreparedProblem,
    brick: &MacroBrick,
    orient_bias: usize,
    flip_y: bool,
    deep_cavity_scan: bool,
    x_floor: f64,
    max_len: f64,
    cur_max_x: f64,
    skyline_x: &mut [f64; SKY_BINS],
    placed: &mut Vec<PlacedInstance>,
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    ys_buf: &mut Vec<f64>,
    safe_gap: f64,
) -> bool {
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let bin_h = (sheet_w / (SKY_BINS as f64)).max(1.0);
    let mut best_choice: Option<(f64, usize, Vec2)> = None;

    for (oi, orient) in brick.orients.iter().enumerate() {
        if orient.w + 2.0 * margin > max_len || orient.h + 2.0 * margin > sheet_w {
            continue;
        }
        let max_px = max_len - margin - orient.w;
        if x_floor > max_px + 1e-6 {
            continue;
        }
        collect_skyline_y_anchors(skyline_x, orient.h, sheet_w, margin, safe_gap, flip_y, ys_buf);

        let orient_pen = if orient_bias == 1 && orient.w > orient.h * 1.15 {
            16.0 // Upright-column bias
        } else if orient_bias == 2 && orient.h > orient.w * 1.15 {
            16.0 // Horizontal-stack bias
        } else {
            0.0
        };

        for &y0 in ys_buf.iter() {
            let b0 = ((y0 / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1) as usize;
            let b1 = (((y0 + orient.h) / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            let mut min_sky = f64::INFINITY;
            for &sx in &skyline_x[b0..=b1] {
                if sx < min_sky {
                    min_sky = sx;
                }
            }
            let mut x = if deep_cavity_scan || brick.is_small {
                x_floor.max(margin)
            } else {
                (min_sky - orient.w * 0.95).max(x_floor).max(margin)
            };

            let mut prev_bad_x: Option<f64> = None;
            let mut valid_x: Option<f64> = None;
            for _ in 0..48 {
                if x > max_px + 1e-7 {
                    break;
                }
                if let Some((best_sc, _, _)) = &best_choice {
                    let lb_new_max = cur_max_x.max(x + orient.w);
                    if 0.62 * lb_new_max + 0.38 * (x + orient.w) - 42.0 > *best_sc {
                        break;
                    }
                }
                match orient_clear_at(
                    prep,
                    orient,
                    Vec2::new(x, y0),
                    placed,
                    grid,
                    cands,
                    max_len,
                    margin,
                    safe_gap,
                ) {
                    Ok(()) => {
                        valid_x = Some(x);
                        break;
                    }
                    Err(jump) => {
                        prev_bad_x = Some(x);
                        x += jump.max(0.4);
                    }
                }
            }
            let Some(mut fx) = valid_x else {
                continue;
            };

            // Bisect `-x` back toward `prev_bad_x` (or `x_floor`) for tight polygon contact
            let mut bad_lo = prev_bad_x.unwrap_or_else(|| (fx - 18.0).max(x_floor).max(margin));
            if bad_lo + 0.12 < fx {
                if orient_clear_at(
                    prep,
                    orient,
                    Vec2::new(bad_lo, y0),
                    placed,
                    grid,
                    cands,
                    max_len,
                    margin,
                    safe_gap,
                )
                .is_ok()
                {
                    fx = bad_lo;
                } else {
                    for _ in 0..7 {
                        let mid = 0.5 * (bad_lo + fx);
                        if orient_clear_at(
                            prep,
                            orient,
                            Vec2::new(mid, y0),
                            placed,
                            grid,
                            cands,
                            max_len,
                            margin,
                            safe_gap,
                        )
                        .is_ok()
                        {
                            fx = mid;
                        } else {
                            bad_lo = mid;
                        }
                    }
                }
            }

            // Corner settle (`±y` then `-x` micro-tuck)
            let mut fy = y0;
            let y_sgn = if flip_y { 1.0 } else { -1.0 };
            let max_py = (sheet_w - margin - orient.h).max(margin);
            for step in [8.0_f64, 2.0, 0.4] {
                let try_y = (fy + y_sgn * step).clamp(margin, max_py);
                if (try_y - fy).abs() > 1e-4
                    && orient_clear_at(
                        prep,
                        orient,
                        Vec2::new(fx, try_y),
                        placed,
                        grid,
                        cands,
                        max_len,
                        margin,
                        safe_gap,
                    )
                    .is_ok()
                {
                    fy = try_y;
                }
            }
            for step in [4.0_f64, 1.0, 0.25] {
                let try_x = (fx - step).max(x_floor).max(margin);
                if fx - try_x > 1e-4
                    && orient_clear_at(
                        prep,
                        orient,
                        Vec2::new(try_x, fy),
                        placed,
                        grid,
                        cands,
                        max_len,
                        margin,
                        safe_gap,
                    )
                    .is_ok()
                {
                    fx = try_x;
                }
            }

            let brick_max_x = fx + orient.w;
            let new_global_max = cur_max_x.max(brick_max_x);
            let mut void_sum = 0.0_f64;
            for p in 0..PROF_BINS {
                let sample_y = fy + orient.h * ((p as f64 + 0.5) / (PROF_BINS as f64));
                let sb = ((sample_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                    as usize;
                let gap_x = (fx + orient.left_prof[p] - skyline_x[sb] - safe_gap).max(0.0);
                void_sum += gap_x.min(260.0);
            }
            let mean_void = void_sum / (PROF_BINS as f64);

            let top_rem = (sheet_w - margin) - (fy + orient.h);
            let bot_rem = fy - margin;
            let mut flush_bonus = 0.0_f64;
            if bot_rem <= 2.0 || top_rem <= 2.0 {
                flush_bonus += 18.0;
            }
            let rem_wall = if flip_y { bot_rem } else { top_rem };
            if rem_wall <= 3.5 {
                flush_bonus += 22.0; // Cleanly seals column to sheet edge!
            } else if !brick.is_small && rem_wall > 28.0 && rem_wall < 105.0 {
                flush_bonus -= 24.0; // Avoid leaving unusable 30..105 mm edge slivers
            }

            let score = 0.62 * new_global_max + 0.38 * brick_max_x + 0.24 * mean_void + orient_pen
                - flush_bonus;
            if best_choice.as_ref().is_none_or(|(bs, _, _)| score < *bs) {
                best_choice = Some((score, oi, Vec2::new(fx, fy)));
            }
        }
    }

    let Some((_, win_oi, win_pos)) = best_choice else {
        return false;
    };
    let orient = &brick.orients[win_oi];
    for m in &orient.members {
        let inst = translate_instance(m, 0, win_pos);
        update_skyline_left(skyline_x, &inst, sheet_w);
        let id = placed.len();
        grid.upsert(id, inst.aabb);
        placed.push(inst);
    }
    true
}

/// Right-Gravity placement (`+x` toward `wall_x`) for the backward pass of Bidirectional Jostle:
/// pure translation (zero reflection/flipping), locking cantilevered right-tail bricks flush against `wall_x`.
#[allow(clippy::too_many_arguments)]
fn place_brick_right_gravity(
    prep: &PreparedProblem,
    brick: &MacroBrick,
    flip_y: bool,
    wall_x: f64,
    cur_min_x: f64,
    right_sky: &mut [f64; SKY_BINS],
    placed: &mut Vec<PlacedInstance>,
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    ys_buf: &mut Vec<f64>,
    safe_gap: f64,
) -> bool {
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let bin_h = (sheet_w / (SKY_BINS as f64)).max(1.0);
    let mut best_choice: Option<(f64, usize, Vec2)> = None;

    for (oi, orient) in brick.orients.iter().enumerate() {
        if orient.w + 2.0 * margin > wall_x || orient.h + 2.0 * margin > sheet_w {
            continue;
        }
        let max_px = wall_x - margin - orient.w;
        collect_skyline_y_anchors(right_sky, orient.h, sheet_w, margin, safe_gap, flip_y, ys_buf);

        for &y0 in ys_buf.iter() {
            let b0 = ((y0 / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1) as usize;
            let b1 = (((y0 + orient.h) / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                as usize;
            let mut max_sky = 0.0_f64;
            for &sx in &right_sky[b0..=b1] {
                if sx > max_sky {
                    max_sky = sx;
                }
            }
            let mut x = if brick.is_small {
                max_px
            } else {
                (max_sky - orient.w * 0.05).min(max_px).max(margin)
            };

            let mut prev_bad_x: Option<f64> = None;
            let mut valid_x: Option<f64> = None;
            for _ in 0..48 {
                if x < margin - 1e-7 {
                    break;
                }
                match orient_clear_at_right(
                    prep,
                    orient,
                    Vec2::new(x, y0),
                    placed,
                    grid,
                    cands,
                    wall_x,
                    margin,
                    safe_gap,
                ) {
                    Ok(()) => {
                        valid_x = Some(x);
                        break;
                    }
                    Err(jump) => {
                        prev_bad_x = Some(x);
                        x -= jump.max(0.4);
                    }
                }
            }
            let Some(mut fx) = valid_x else {
                continue;
            };

            let mut bad_hi = prev_bad_x.unwrap_or_else(|| (fx + 18.0).min(max_px));
            if fx + 0.12 < bad_hi {
                if orient_clear_at_right(
                    prep,
                    orient,
                    Vec2::new(bad_hi, y0),
                    placed,
                    grid,
                    cands,
                    wall_x,
                    margin,
                    safe_gap,
                )
                .is_ok()
                {
                    fx = bad_hi;
                } else {
                    for _ in 0..7 {
                        let mid = 0.5 * (fx + bad_hi);
                        if orient_clear_at_right(
                            prep,
                            orient,
                            Vec2::new(mid, y0),
                            placed,
                            grid,
                            cands,
                            wall_x,
                            margin,
                            safe_gap,
                        )
                        .is_ok()
                        {
                            fx = mid;
                        } else {
                            bad_hi = mid;
                        }
                    }
                }
            }

            let brick_min_x = fx;
            let new_global_min = cur_min_x.min(brick_min_x);
            let mut void_sum = 0.0_f64;
            for p in 0..PROF_BINS {
                let sample_y = y0 + orient.h * ((p as f64 + 0.5) / (PROF_BINS as f64));
                let sb = ((sample_y / bin_h).floor() as isize).clamp(0, SKY_BINS as isize - 1)
                    as usize;
                let gap_x = (right_sky[sb] - (fx + orient.right_prof[p]) - safe_gap).max(0.0);
                void_sum += gap_x.min(260.0);
            }
            let mean_void = void_sum / (PROF_BINS as f64);
            let score =
                0.62 * (wall_x - new_global_min) + 0.38 * (wall_x - brick_min_x) + 0.24 * mean_void;
            if best_choice.as_ref().is_none_or(|(bs, _, _)| score < *bs) {
                best_choice = Some((score, oi, Vec2::new(fx, y0)));
            }
        }
    }

    let Some((_, win_oi, win_pos)) = best_choice else {
        return false;
    };
    let orient = &brick.orients[win_oi];
    for m in &orient.members {
        let inst = translate_instance(m, 0, win_pos);
        update_skyline_right(right_sky, &inst, sheet_w);
        let id = placed.len();
        grid.upsert(id, inst.aabb);
        placed.push(inst);
    }
    true
}

fn assign_canonical_set_ids(prep: &PreparedProblem, n_sets: usize, insts: &mut [PlacedInstance]) -> bool {
    let mut counts = vec![0usize; prep.pieces.len()];
    for inst in insts.iter_mut() {
        let s = inst.spec_idx;
        let q = prep.problem.pieces[s].quantity;
        if q == 0 {
            return false;
        }
        inst.set_id = (counts[s] / q) + 1;
        counts[s] += 1;
    }
    for (s, &c) in counts.iter().enumerate() {
        if c != n_sets * prep.problem.pieces[s].quantity {
            return false;
        }
    }
    true
}

/// Completes a partial crystal-core layout (`placed` + `placed_by_spec`) for `n_sets` inside `[0, max_sheet_len]`
/// by packing all remaining panels, truncated stragglers, curved-arc stacks, and small filler pieces via
/// exact continuous-contour Skyline BLF.
#[allow(clippy::too_many_arguments)]
pub fn pack_remainders_skyline(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_sets: usize,
    max_sheet_len: f64,
    safe_gap: f64,
    placed_by_spec: &mut [usize],
    placed: &mut Vec<PlacedInstance>,
    grid: &mut SpatialIndex,
    variant_hint: usize,
    deadline: Instant,
) -> bool {
    let mut demand = vec![0usize; prep.pieces.len()];
    let mut total_rem = 0usize;
    for s in 0..prep.pieces.len() {
        let is_panel_or_arc =
            prep.pieces[s].area >= 7_500.0 || detect_curved_arc_chord(prep, s).is_some();
        if is_panel_or_arc {
            let full = n_sets * prep.problem.pieces[s].quantity;
            demand[s] = full.saturating_sub(placed_by_spec[s]);
            total_rem += demand[s];
        }
    }
    if total_rem == 0 {
        return true;
    }
    if Instant::now() >= deadline {
        return false;
    }

    let sheet_w = prep.problem.width;
    let mut base_sky = [0.0_f64; SKY_BINS];
    let mut base_max_x = 0.0_f64;
    for inst in placed.iter() {
        update_skyline_left(&mut base_sky, inst, sheet_w);
        if inst.aabb.max_x > base_max_x {
            base_max_x = inst.aabb.max_x;
        }
    }

    let base_len = placed.len();
    let total_cap = base_len + total_rem + 16;
    let max_tries = if total_rem > 36 { 1usize } else { 2usize };
    let modes = [variant_hint % 2, (variant_hint + 1) % 2];
    let mut best_attempt: Option<(f64, Vec<PlacedInstance>)> = None;
    let mut cands = Vec::with_capacity(64);
    let mut ys_buf = Vec::with_capacity(28);

    for (try_idx, &decomp_mode) in modes.iter().take(max_tries).enumerate() {
        if try_idx > 0 && Instant::now() >= deadline {
            break;
        }
        let mut bricks = decompose_demand_into_bricks(prep, cells, &demand, decomp_mode, safe_gap);
        // Large/medium macro-bricks first, deferring small filler pieces (`is_small`) for interior pockets last!
        bricks.sort_by(|a, b| {
            a.is_small
                .cmp(&b.is_small)
                .then_with(|| match (variant_hint + try_idx) % 3 {
                    0 => b.solid_area.total_cmp(&a.solid_area),
                    1 => b.max_dim.total_cmp(&a.max_dim),
                    _ => (b.solid_area + b.min_w * 190.0)
                        .total_cmp(&(a.solid_area + a.min_w * 190.0)),
                })
        });

        let mut trial_placed = placed.clone();
        trial_placed.reserve(total_rem);
        let mut trial_grid = SpatialIndex::new(max_sheet_len + 200.0, sheet_w, 120.0, total_cap);
        for (idx, inst) in trial_placed.iter().enumerate() {
            trial_grid.upsert(idx, inst.aabb);
        }
        let mut sky = base_sky;
        let mut cur_mx = base_max_x;
        let orient_bias = (variant_hint + try_idx) % 3;
        let flip_y = (variant_hint + try_idx) % 2 == 1;
        let mut all_ok = true;

        for (bi, brick) in bricks.iter().enumerate() {
            if (bi & 7) == 0 && Instant::now() >= deadline {
                all_ok = false;
                break;
            }
            if !place_brick_left_gravity(
                prep,
                brick,
                orient_bias,
                flip_y ^ (bi % 4 == 3),
                true,
                1e-4,
                max_sheet_len,
                cur_mx,
                &mut sky,
                &mut trial_placed,
                &mut trial_grid,
                &mut cands,
                &mut ys_buf,
                safe_gap,
            ) {
                all_ok = false;
                break;
            }
            for inst in &trial_placed[(trial_placed.len() - brick.orients[0].members.len())..] {
                if inst.aabb.max_x > cur_mx {
                    cur_mx = inst.aabb.max_x;
                }
            }
        }

        if all_ok {
            if best_attempt.as_ref().is_none_or(|(bmx, _)| cur_mx < *bmx) {
                best_attempt = Some((cur_mx, trial_placed));
            }
            if cur_mx <= base_max_x + 40.0 || try_idx >= 1 {
                break;
            }
        }
    }

    let Some((_, mut won_placed)) = best_attempt else {
        return false;
    };
    let full_cap = (n_sets * prep.pieces_per_set).max(won_placed.len()) + 32;
    grid.clear(full_cap);
    for (idx, inst) in won_placed.iter_mut().enumerate() {
        if idx >= base_len {
            let s = inst.spec_idx;
            let q = prep.problem.pieces[s].quantity.max(1);
            inst.set_id = (placed_by_spec[s] / q) + 1;
            placed_by_spec[s] += 1;
        }
        grid.upsert(idx, inst.aabb);
    }
    *placed = won_placed;
    true
}

/// Appends `+1` (or `+2`) complete mixed sets onto a valid `cur_n`-set layout using continuous-contour
/// Skyline BLF + Chiral `PeerPair` & `180° SelfPair` macro-bricks (replaces coarse 6 mm BitsetSheet appender).
pub fn append_sets_skyline(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    base_insts: &[PlacedInstance],
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if base_insts.is_empty() || prep.pieces_per_set == 0 || Instant::now() >= deadline {
        return None;
    }
    let mut cur_insts = base_insts.to_vec();
    let mut cur_n = cur_insts.len() / prep.pieces_per_set;
    if cur_n == 0 || cur_n >= prep.n_max_strict {
        return None;
    }

    let l = prep.problem.length;
    let w = prep.problem.width;
    let set_area = prep.problem.set_area().max(1.0);
    let one_set_demand: Vec<usize> = prep.problem.pieces.iter().map(|p| p.quantity).collect();
    let mut gained_any = false;

    while cur_n < prep.n_max_strict && Instant::now() < deadline {
        let used_mx = layout_used_max_x(&cur_insts);
        let used_solid = (cur_n as f64) * set_area;
        let total_free = (l * w - used_solid).max(0.0);
        if total_free < set_area * 1.015 {
            break;
        }

        let mut base_sky = [0.0_f64; SKY_BINS];
        for inst in &cur_insts {
            update_skyline_left(&mut base_sky, inst, w);
        }
        let next_set_id = cur_n + 1;
        let total_cap = cur_insts.len() + prep.pieces_per_set + 16;
        let found = AtomicBool::new(false);

        let winners: Vec<(f64, Vec<PlacedInstance>)> = (0..6usize)
            .into_par_iter()
            .filter_map(|strat| {
                if Instant::now() >= deadline || found.load(Ordering::Relaxed) {
                    return None;
                }
                let decomp_mode = strat % 3;
                let mut bricks = decompose_demand_into_bricks(
                    prep,
                    cells,
                    &one_set_demand,
                    decomp_mode,
                    STAGE1_SAFE_GAP,
                );
                bricks.sort_by(|a, b| {
                    a.is_small
                        .cmp(&b.is_small)
                        .then_with(|| match strat / 2 {
                            0 => (b.solid_area + b.min_w * 210.0)
                                .total_cmp(&(a.solid_area + a.min_w * 210.0)),
                            1 => b.max_dim.total_cmp(&a.max_dim),
                            _ => b.solid_area.total_cmp(&a.solid_area),
                        })
                });

                let mut placed = cur_insts.clone();
                placed.reserve(prep.pieces_per_set);
                let mut grid = SpatialIndex::new(l + 100.0, w, 120.0, total_cap);
                for (idx, inst) in placed.iter().enumerate() {
                    grid.upsert(idx, inst.aabb);
                }
                let mut sky = base_sky;
                let mut cur_mx = used_mx;
                let mut cands = Vec::with_capacity(64);
                let mut ys_buf = Vec::with_capacity(28);
                let orient_bias = match strat {
                    0 | 3 => 1, // Upright columns in narrow right tail!
                    1 | 4 => 2, // Horizontal rows
                    _ => 0,
                };
                let flip_y = strat % 2 == 1;
                let base_count = cur_insts.len();

                for (bi, brick) in bricks.iter().enumerate() {
                    if (bi & 3) == 0
                        && (Instant::now() >= deadline || found.load(Ordering::Relaxed))
                    {
                        return None;
                    }
                    let x_floor = if !brick.is_small && strat >= 3 && used_mx > 520.0 {
                        (used_mx - 480.0).max(1e-4)
                    } else {
                        1e-4
                    };
                    let prev_len = placed.len();
                    if !place_brick_left_gravity(
                        prep,
                        brick,
                        orient_bias,
                        flip_y,
                        true,
                        x_floor,
                        l,
                        cur_mx,
                        &mut sky,
                        &mut placed,
                        &mut grid,
                        &mut cands,
                        &mut ys_buf,
                        STAGE1_SAFE_GAP,
                    ) {
                        return None;
                    }
                    for inst in &mut placed[prev_len..] {
                        inst.set_id = next_set_id;
                        if inst.aabb.max_x > cur_mx {
                            cur_mx = inst.aabb.max_x;
                        }
                    }
                }

                // Verify exact counts for the appended set
                let mut got = vec![0usize; prep.pieces.len()];
                for inst in &placed[base_count..] {
                    got[inst.spec_idx] += 1;
                }
                if got != one_set_demand {
                    return None;
                }
                found.store(true, Ordering::Relaxed);
                Some((cur_mx, placed))
            })
            .collect();

        if let Some((_, best_layout)) = winners
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
        {
            cur_insts = best_layout;
            cur_n += 1;
            gained_any = true;
            continue;
        }

        // Tail-Window + New-Set Combined Skyline Repack:
        // Breaks artificial vertical band walls (e.g. X = 5450 mm) by vacating the last 900 mm
        // alongside the new set so old + new pieces co-rotate (`0°/90°` + `PeerPair`) across [x_cut, L].
        if Instant::now() + Duration::from_millis(180) < deadline && used_mx > 750.0 {
            let mut combined_win: Option<Vec<PlacedInstance>> = None;
            let rep_cap_dl = (Instant::now() + Duration::from_millis(160)).min(deadline);
            for span in [900.0_f64, 1450.0_f64] {
                if Instant::now() + Duration::from_millis(45) >= rep_cap_dl {
                    break;
                }
                let x_cut = (used_mx - span).max(0.0);
                let mut fixed_obs: Vec<PlacedInstance> = Vec::with_capacity(cur_insts.len());
                let mut ruined: Vec<(usize, usize, usize)> = Vec::new();
                for (i, inst) in cur_insts.iter().enumerate() {
                    if inst.aabb.max_x <= x_cut {
                        fixed_obs.push(inst.clone());
                    } else {
                        ruined.push((i, inst.spec_idx, inst.set_id));
                    }
                }
                if ruined.len() <= 72 {
                    let base_len = cur_insts.len();
                    let mut new_offset = 0usize;
                    for (sp, &q_sp) in one_set_demand.iter().enumerate() {
                        for _ in 0..q_sp {
                            ruined.push((base_len + new_offset, sp, next_set_id));
                            new_offset += 1;
                        }
                    }
                    for v_seed in 0..3usize {
                        if Instant::now() >= rep_cap_dl {
                            break;
                        }
                        let sub_dl = (Instant::now() + Duration::from_millis(55)).min(rep_cap_dl);
                        if let Some(repacked) = recreate_window_skyline(
                            prep,
                            cells,
                            &fixed_obs,
                            &ruined,
                            x_cut,
                            l,
                            STAGE1_SAFE_GAP,
                            v_seed,
                            sub_dl,
                        ) {
                            let mut out = fixed_obs.clone();
                            out.extend(repacked.into_iter().map(|(_, inst)| inst));
                            if out.len() == cur_insts.len() + prep.pieces_per_set {
                                combined_win = Some(out);
                                break;
                            }
                        }
                    }
                }
                if combined_win.is_some() {
                    break;
                }
            }
            if let Some(win_layout) = combined_win {
                cur_insts = win_layout;
                cur_n += 1;
                gained_any = true;
                continue;
            }
        }

        // Unbundled Single-Piece Fallback + Soft Tail-Append + Windowed Sparrow Repair:
        // When rigid MacroBricks miss by 1-8 pieces, place each piece independently into cavities/tail
        // and invoke focused tail-window Sparrow separation for any remaining unplaced pieces!
        if Instant::now() + Duration::from_millis(80) < deadline {
            let mut single_bricks =
                decompose_demand_into_bricks(prep, cells, &one_set_demand, 3, STAGE1_SAFE_GAP);
            let mut best_soft: Option<(usize, f64, Vec<PlacedInstance>, Vec<usize>)> = None;

            for strat in 0..3usize {
                if Instant::now() + Duration::from_millis(40) >= deadline {
                    break;
                }
                single_bricks.sort_by(|a, b| match strat {
                    0 => b.solid_area.total_cmp(&a.solid_area),
                    1 => b.max_dim.total_cmp(&a.max_dim),
                    _ => (b.solid_area + b.min_w * 200.0)
                        .total_cmp(&(a.solid_area + a.min_w * 200.0)),
                });
                let mut placed = cur_insts.clone();
                placed.reserve(prep.pieces_per_set);
                let mut grid = SpatialIndex::new(l + 100.0, w, 120.0, total_cap);
                for (idx, inst) in placed.iter().enumerate() {
                    grid.upsert(idx, inst.aabb);
                }
                let mut sky = base_sky;
                let mut cur_mx = used_mx;
                let mut cands = Vec::with_capacity(64);
                let mut ys_buf = Vec::with_capacity(32);
                let mut unplaced_specs: Vec<usize> = Vec::new();
                let mut unplaced_area = 0.0_f64;

                for (bi, brick) in single_bricks.iter().enumerate() {
                    if (bi & 3) == 0 && Instant::now() >= deadline {
                        break;
                    }
                    let prev_len = placed.len();
                    if place_brick_left_gravity(
                        prep,
                        brick,
                        strat % 3,
                        strat % 2 == 1,
                        true,
                        1e-4,
                        l,
                        cur_mx,
                        &mut sky,
                        &mut placed,
                        &mut grid,
                        &mut cands,
                        &mut ys_buf,
                        STAGE1_SAFE_GAP,
                    ) {
                        for inst in &mut placed[prev_len..] {
                            inst.set_id = next_set_id;
                            if inst.aabb.max_x > cur_mx {
                                cur_mx = inst.aabb.max_x;
                            }
                        }
                    } else {
                        let sp = brick.orients[0].members[0].spec_idx;
                        unplaced_specs.push(sp);
                        unplaced_area += prep.pieces[sp].area;
                    }
                }

                if unplaced_specs.is_empty() && placed.len() == cur_insts.len() + prep.pieces_per_set {
                    best_soft = Some((0, 0.0, placed, Vec::new()));
                    break;
                }
                if best_soft
                    .as_ref()
                    .is_none_or(|(bc, ba, _, _)| (unplaced_specs.len(), unplaced_area) < (*bc, *ba))
                {
                    best_soft = Some((unplaced_specs.len(), unplaced_area, placed, unplaced_specs));
                }
            }

            if let Some((cnt, _, partial_placed, unplaced_specs)) = best_soft {
                if cnt == 0 {
                    cur_insts = partial_placed;
                    cur_n += 1;
                    gained_any = true;
                    continue;
                }
                let max_repair = (prep.pieces_per_set / 3).clamp(2, 8);
                if cnt <= max_repair && Instant::now() + Duration::from_millis(120) < deadline {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    let rep_budget = rem.min(Duration::from_millis(850));
                    if let Some(repaired) = crate::solver::sparrow::soft_append_tail_repair(
                        prep,
                        &partial_placed,
                        &unplaced_specs,
                        next_set_id,
                        (used_mx - 420.0).max(0.0),
                        rep_budget,
                        deadline,
                    ) {
                        cur_insts = repaired;
                        cur_n += 1;
                        gained_any = true;
                        continue;
                    }
                }
            }
        }
        break;
    }

    if gained_any {
        Some(cur_insts)
    } else {
        None
    }
}

/// Runs one Left-Gravity decode of `bricks[order]` onto `[0, max_len]`, returning `(used_max_x, placed, brick_spans)`
/// where `brick_spans[k] = (min_x, max_x)` of the `k`-th placed brick in `order`.
#[allow(clippy::type_complexity)]
fn decode_bricks_left(
    prep: &PreparedProblem,
    bricks: &[MacroBrick],
    order: &[usize],
    orient_biases: &[u8],
    flip_y: bool,
    max_len: f64,
    total_pieces: usize,
    safe_gap: f64,
    deadline: Instant,
) -> Option<(f64, Vec<PlacedInstance>, Vec<(usize, f64, f64)>)> {
    let sheet_w = prep.problem.width;
    let mut placed = Vec::with_capacity(total_pieces);
    let mut grid = SpatialIndex::new(max_len + 200.0, sheet_w, 120.0, total_pieces + 16);
    let mut sky = [0.0_f64; SKY_BINS];
    let mut cands = Vec::with_capacity(64);
    let mut ys_buf = Vec::with_capacity(28);
    let mut spans = Vec::with_capacity(order.len());
    let mut cur_mx = 0.0_f64;

    for (step, &b_idx) in order.iter().enumerate() {
        if (step & 15) == 0 && Instant::now() >= deadline {
            return None;
        }
        let brick = &bricks[b_idx];
        let prev_len = placed.len();
        let deep = brick.is_small || step + 8 >= order.len();
        if !place_brick_left_gravity(
            prep,
            brick,
            orient_biases[b_idx] as usize,
            flip_y ^ (step % 5 == 4),
            deep,
            1e-4,
            max_len,
            cur_mx,
            &mut sky,
            &mut placed,
            &mut grid,
            &mut cands,
            &mut ys_buf,
            safe_gap,
        ) {
            return None;
        }
        let mut b_min_x = f64::INFINITY;
        let mut b_max_x = 0.0_f64;
        for inst in &placed[prev_len..] {
            b_min_x = b_min_x.min(inst.aabb.min_x);
            b_max_x = b_max_x.max(inst.aabb.max_x);
        }
        if b_max_x > cur_mx {
            cur_mx = b_max_x;
        }
        spans.push((b_idx, b_min_x, b_max_x));
    }
    Some((cur_mx, placed, spans))
}

/// Runs one Bidirectional Jostle Cycle (`Left -> Right against L_cur -> Re-order by +min_x -> Left`),
/// compacting loose right-tail cantilevers into tight flat columns without ever violating `safe_gap`.
fn jostle_oscillate_once(
    prep: &PreparedProblem,
    bricks: &[MacroBrick],
    prev_spans: &[(usize, f64, f64)],
    orient_biases: &[u8],
    wall_x: f64,
    total_pieces: usize,
    safe_gap: f64,
    deadline: Instant,
) -> Option<(f64, Vec<PlacedInstance>, Vec<usize>, Vec<(usize, f64, f64)>)> {
    if Instant::now() >= deadline {
        return None;
    }
    // 1. Sort non-small bricks by `max_x` DESCENDING for Right-Gravity push against `wall_x`
    let mut right_order: Vec<(usize, f64)> = prev_spans
        .iter()
        .map(|&(bi, _, mx)| (bi, if bricks[bi].is_small { -1.0 } else { mx }))
        .collect();
    right_order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let sheet_w = prep.problem.width;
    let r_cap = (wall_x * 1.08).max(wall_x + 120.0);
    let mut r_placed = Vec::with_capacity(total_pieces);
    let mut r_grid = SpatialIndex::new(r_cap + 200.0, sheet_w, 120.0, total_pieces + 16);
    let mut r_sky = [r_cap; SKY_BINS];
    let mut cands = Vec::with_capacity(64);
    let mut ys_buf = Vec::with_capacity(28);
    let mut r_min_by_brick = vec![0.0_f64; bricks.len()];
    let mut cur_min_x = r_cap;

    for (step, &(b_idx, _)) in right_order.iter().enumerate() {
        if (step & 15) == 0 && Instant::now() >= deadline {
            return None;
        }
        let prev_len = r_placed.len();
        if !place_brick_right_gravity(
            prep,
            &bricks[b_idx],
            step % 2 == 1,
            r_cap,
            cur_min_x,
            &mut r_sky,
            &mut r_placed,
            &mut r_grid,
            &mut cands,
            &mut ys_buf,
            safe_gap,
        ) {
            return None;
        }
        let mut b_min = f64::INFINITY;
        for inst in &r_placed[prev_len..] {
            b_min = b_min.min(inst.aabb.min_x);
        }
        if b_min < cur_min_x {
            cur_min_x = b_min;
        }
        r_min_by_brick[b_idx] = b_min;
    }

    // 2. Sort non-small bricks by `min_x` ASCENDING from the Right-Gravity layout and pack Left!
    let mut new_order: Vec<usize> = (0..bricks.len()).collect();
    new_order.sort_by(|&a, &b| {
        bricks[a]
            .is_small
            .cmp(&bricks[b].is_small)
            .then_with(|| r_min_by_brick[a].total_cmp(&r_min_by_brick[b]))
    });

    let (new_mx, l_placed, l_spans) = decode_bricks_left(
        prep,
        bricks,
        &new_order,
        orient_biases,
        false,
        r_cap,
        total_pieces,
        safe_gap,
        deadline,
    )?;
    Some((new_mx, l_placed, new_order, l_spans))
}

/// Unbundles a near-sheet MacroBrick layout into individual pieces and slides each piece
/// strictly leftward (`-x`) toward `0` using `SpatialIndex` + `chunk_pair_clear_dx` + bisection,
/// collapsing staircase steps between adjacent multi-piece bricks.
fn unbundle_compact_left_fast(
    prep: &PreparedProblem,
    insts: &[PlacedInstance],
    max_len: f64,
    safe_gap: f64,
    deadline: Instant,
) -> (f64, Vec<PlacedInstance>) {
    if insts.is_empty() || Instant::now() >= deadline {
        return (layout_used_max_x(insts), insts.to_vec());
    }
    let sheet_w = prep.problem.width;
    let margin = 1e-4;
    let mut placed = insts.to_vec();
    let mut grid = SpatialIndex::new(max_len + 200.0, sheet_w, 120.0, placed.len() + 8);
    for (idx, inst) in placed.iter().enumerate() {
        grid.upsert(idx, inst.aabb);
    }
    let mut order: Vec<usize> = (0..placed.len()).collect();
    order.sort_by(|&a, &b| placed[a].aabb.min_x.total_cmp(&placed[b].aabb.min_x));
    let mut cands = Vec::with_capacity(48);

    for (step, &idx) in order.iter().enumerate() {
        if (step & 15) == 0 && Instant::now() >= deadline {
            break;
        }
        let orig = placed[idx].clone();
        grid.remove(idx);

        let mut hi_x = 0.0_f64;
        let mut lo_x = -(orig.aabb.min_x - margin).max(0.0);
        if lo_x < -0.25 {
            // Walk leftward from 0 toward `lo_x` in adaptive probes, then bisect exact clear contact
            let mut probe = 18.0_f64;
            let mut hit_bad = false;
            while hi_x - probe > lo_x {
                let try_dx = hi_x - probe;
                let cand = translate_instance(&orig, orig.set_id, Vec2::new(try_dx, 0.0));
                let ok = inside_sheet_len(&cand, prep, max_len, margin, safe_gap) && {
                    grid.query(cand.aabb.expanded(safe_gap), usize::MAX, &mut cands);
                    cands
                        .iter()
                        .all(|&nid| !instances_violate_gap(&cand, &placed[nid], prep, safe_gap))
                };
                if ok {
                    hi_x = try_dx;
                    probe *= 1.85;
                } else {
                    lo_x = try_dx;
                    hit_bad = true;
                    break;
                }
            }
            if !hit_bad && lo_x < hi_x - 0.1 {
                let cand = translate_instance(&orig, orig.set_id, Vec2::new(lo_x, 0.0));
                let ok = inside_sheet_len(&cand, prep, max_len, margin, safe_gap) && {
                    grid.query(cand.aabb.expanded(safe_gap), usize::MAX, &mut cands);
                    cands
                        .iter()
                        .all(|&nid| !instances_violate_gap(&cand, &placed[nid], prep, safe_gap))
                };
                if ok {
                    hi_x = lo_x;
                } else {
                    hit_bad = true;
                }
            }
            if hit_bad {
                for _ in 0..6 {
                    let mid = 0.5 * (lo_x + hi_x);
                    let cand = translate_instance(&orig, orig.set_id, Vec2::new(mid, 0.0));
                    let ok = inside_sheet_len(&cand, prep, max_len, margin, safe_gap) && {
                        grid.query(cand.aabb.expanded(safe_gap), usize::MAX, &mut cands);
                        cands
                            .iter()
                            .all(|&nid| !instances_violate_gap(&cand, &placed[nid], prep, safe_gap))
                    };
                    if ok {
                        hi_x = mid;
                    } else {
                        lo_x = mid;
                    }
                }
            }
        }

        let moved = if hi_x < -1e-4 {
            translate_instance(&orig, orig.set_id, Vec2::new(hi_x, 0.0))
        } else {
            orig
        };
        grid.upsert(idx, moved.aabb);
        placed[idx] = moved;
    }

    (layout_used_max_x(&placed), placed)
}

/// Searches for `n_target` complete sets on `[0, ext_length]` across all Rayon threads using
/// MacroBrick Skyline BLF + Bidirectional Left-Right Jostle + Bottleneck-First Sequence Mutation.
/// Returns up to `8` shortest strictly-feasible (`0.0` overlap) layouts sorted by `used_max_x`.
pub fn solve_extended_jostle_seeds(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_target: usize,
    ext_length: f64,
    deadline: Instant,
) -> Vec<(f64, Vec<PlacedInstance>)> {
    solve_extended_jostle_seeds_with_seed(prep, cells, n_target, ext_length, 0, deadline)
}

fn solve_extended_jostle_seeds_with_seed(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    n_target: usize,
    ext_length: f64,
    base_seed: u64,
    deadline: Instant,
) -> Vec<(f64, Vec<PlacedInstance>)> {
    if n_target == 0 || n_target > prep.n_max_strict || Instant::now() >= deadline {
        return Vec::new();
    }
    let total_pieces = n_target * prep.pieces_per_set;
    if total_pieces == 0 || total_pieces > 900 {
        return Vec::new();
    }

    let demand: Vec<usize> = prep
        .problem
        .pieces
        .iter()
        .map(|p| n_target * p.quantity)
        .collect();
    let sheet_l = prep.problem.length;
    let found_in_sheet = AtomicBool::new(false);
    let global_best_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let collected: Mutex<Vec<(f64, Vec<PlacedInstance>)>> = Mutex::new(Vec::with_capacity(12));

    let n_workers = rayon::current_num_threads().clamp(2, 12);
    (0..n_workers).into_par_iter().for_each(|w_id| {
        if Instant::now() >= deadline || found_in_sheet.load(Ordering::Relaxed) {
            return;
        }
        let decomp_mode = (w_id + (base_seed as usize)) % 3;
        let bricks =
            decompose_demand_into_bricks(prep, cells, &demand, decomp_mode, STAGE1_SAFE_GAP);
        if bricks.is_empty() {
            return;
        }
        let num_large = bricks.iter().filter(|b| !b.is_small).count();
        let mut order: Vec<usize> = (0..bricks.len()).collect();
        order.sort_by(|&a, &b| {
            bricks[a]
                .is_small
                .cmp(&bricks[b].is_small)
                .then_with(|| match (w_id + (base_seed as usize)) % 4 {
                    0 => bricks[b].solid_area.total_cmp(&bricks[a].solid_area),
                    1 => bricks[b].max_dim.total_cmp(&bricks[a].max_dim),
                    2 => (bricks[b].solid_area * bricks[b].fill)
                        .total_cmp(&(bricks[a].solid_area * bricks[a].fill)),
                    _ => (bricks[b].solid_area + bricks[b].min_w * 200.0)
                        .total_cmp(&(bricks[a].solid_area + bricks[a].min_w * 200.0)),
                })
        });

        let mut orient_biases = vec![((w_id + (base_seed as usize)) % 3) as u8; bricks.len()];
        let mut rng = StdRng::seed_from_u64(
            0xD1B5_4A32_D192_ED03_u64
                .wrapping_add(base_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add((n_target as u64) * 9973)
                .wrapping_add((w_id as u64) * 131_071),
        );

        let Some((mut best_mx, mut best_insts, mut cur_spans)) = decode_bricks_left(
            prep,
            &bricks,
            &order,
            &orient_biases,
            w_id % 2 == 1,
            ext_length,
            total_pieces,
            STAGE1_SAFE_GAP,
            deadline,
        ) else {
            return;
        };

        let record_layout = |mut mx: f64, mut layout: Vec<PlacedInstance>| {
            if mx > sheet_l && mx <= sheet_l * 1.045 && Instant::now() + Duration::from_millis(35) < deadline {
                let (cm_x, cm_lay) = unbundle_compact_left_fast(
                    prep,
                    &layout,
                    mx + 1.0,
                    STAGE1_SAFE_GAP,
                    deadline,
                );
                if cm_x + 0.1 < mx {
                    mx = cm_x;
                    layout = cm_lay;
                }
            }
            if !assign_canonical_set_ids(prep, n_target, &mut layout) {
                return;
            }
            if mx <= sheet_l {
                found_in_sheet.store(true, Ordering::Relaxed);
            }
            let mut prev = global_best_bits.load(Ordering::Relaxed);
            while mx < f64::from_bits(prev) {
                match global_best_bits.compare_exchange_weak(
                    prev,
                    mx.to_bits(),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(act) => prev = act,
                }
            }
            let mut guard = collected.lock().unwrap();
            if !guard.iter().any(|(emx, _)| (emx - mx).abs() < 0.35) {
                guard.push((mx, layout));
                guard.sort_by(|a, b| a.0.total_cmp(&b.0));
                if guard.len() > 8 {
                    guard.truncate(8);
                }
            }
        };

        record_layout(best_mx, best_insts.clone());
        if found_in_sheet.load(Ordering::Relaxed) {
            return;
        }

        // Run up to 3 Bidirectional Left-Right Jostle oscillations on initial order
        for _ in 0..3 {
            if Instant::now() >= deadline || found_in_sheet.load(Ordering::Relaxed) {
                return;
            }
            if let Some((jmx, jinsts, jorder, jspans)) = jostle_oscillate_once(
                prep,
                &bricks,
                &cur_spans,
                &orient_biases,
                best_mx,
                total_pieces,
                STAGE1_SAFE_GAP,
                deadline,
            ) {
                if jmx + 0.5 < best_mx {
                    best_mx = jmx;
                    best_insts = jinsts;
                    order = jorder;
                    cur_spans = jspans;
                    record_layout(best_mx, best_insts.clone());
                    if found_in_sheet.load(Ordering::Relaxed) {
                        return;
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        // Bottleneck-First & Late-Acceptance Sequence + Orientation Search
        let mut cur_order = order.clone();
        let mut cur_biases = orient_biases.clone();
        let mut cur_mx = best_mx;
        let mut iter = 0usize;
        while Instant::now() < deadline && !found_in_sheet.load(Ordering::Relaxed) && num_large >= 2
        {
            iter += 1;
            let mut cand_order = cur_order.clone();
            let mut cand_biases = cur_biases.clone();

            if iter % 3 != 0 && !cur_spans.is_empty() {
                // Bottleneck-First: find rightmost non-small brick and move it earlier in sequence!
                if let Some((bottleneck_bi, _, _)) = cur_spans
                    .iter()
                    .copied()
                    .filter(|&(bi, _, _)| !bricks[bi].is_small)
                    .max_by(|a, b| a.2.total_cmp(&b.2))
                {
                    if let Some(pos) = cand_order[..num_large]
                        .iter()
                        .position(|&x| x == bottleneck_bi)
                    {
                        if pos > 0 {
                            let jump_back = rng.gen_range(1..=pos.min(10));
                            let target_pos = pos - jump_back;
                            let val = cand_order.remove(pos);
                            cand_order.insert(target_pos, val);
                            cand_biases[bottleneck_bi] = (cand_biases[bottleneck_bi] + 1) % 3;
                        }
                    }
                }
            } else {
                let a = rng.gen_range(0..num_large);
                let b = rng.gen_range(0..num_large);
                cand_order.swap(a, b);
                let c = cand_order[rng.gen_range(0..num_large)];
                cand_biases[c] = rng.gen_range(0..3);
            }

            let cap_len = (best_mx + 65.0).min(ext_length);
            if let Some((mut nmx, mut ninsts, mut nspans)) = decode_bricks_left(
                prep,
                &bricks,
                &cand_order,
                &cand_biases,
                iter % 4 == 2,
                cap_len,
                total_pieces,
                STAGE1_SAFE_GAP,
                deadline,
            ) {
                if nmx <= best_mx + 22.0 && Instant::now() < deadline {
                    if let Some((jmx, jinsts, jorder, jspans)) = jostle_oscillate_once(
                        prep,
                        &bricks,
                        &nspans,
                        &cand_biases,
                        nmx,
                        total_pieces,
                        STAGE1_SAFE_GAP,
                        deadline,
                    ) {
                        if jmx < nmx {
                            nmx = jmx;
                            ninsts = jinsts;
                            cand_order = jorder;
                            nspans = jspans;
                        }
                    }
                }
                // Late-Acceptance acceptance within +18 mm of `cur_mx`
                if nmx < cur_mx + 18.0 {
                    cur_mx = nmx;
                    cur_order = cand_order;
                    cur_biases = cand_biases;
                    cur_spans = nspans;
                }
                if nmx + 0.25 < best_mx {
                    best_mx = nmx;
                    best_insts = ninsts;
                    orient_biases = cur_biases.clone();
                    record_layout(best_mx, best_insts.clone());
                }
            }
        }
        let _ = orient_biases;
    });

    let mut out = collected.into_inner().unwrap();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Stage 1E solver: climbs `n` upward from `floor_n` using `solve_extended_jostle_seeds`
/// whenever a strictly feasible layout fits within `[0, L]`.
pub fn solve_jostle_metaheuristic(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    floor_n: usize,
    seed: u64,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    if prep.n_max_strict == 0 || Instant::now() >= deadline {
        return None;
    }
    let sheet_l = prep.problem.length;
    let mut best_win: Option<Vec<PlacedInstance>> = None;
    let mut target_n = if floor_n == 0 {
        ((prep.problem.sheet_area() * 0.68 / prep.problem.set_area().max(1.0)).floor() as usize)
            .clamp(1, prep.n_max_strict)
    } else {
        (floor_n + 1).min(prep.n_max_strict)
    };

    let mut cur_seed = seed;
    while target_n <= prep.n_max_strict && Instant::now() + Duration::from_millis(80) < deadline {
        if target_n * prep.pieces_per_set > 850 {
            break;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        let step_dl = if target_n == floor_n + 1 {
            if floor_n <= 10 && rem >= Duration::from_millis(900) {
                (Instant::now() + rem.mul_f64(0.55)).min(deadline)
            } else {
                deadline
            }
        } else {
            (Instant::now() + Duration::from_secs_f64((rem.as_secs_f64() * 0.65).max(0.25)))
                .min(deadline)
        };
        let seeds = solve_extended_jostle_seeds_with_seed(
            prep,
            cells,
            target_n,
            sheet_l * 1.14,
            cur_seed,
            step_dl,
        );
        if let Some((mx, insts)) = seeds.into_iter().next() {
            if mx <= sheet_l {
                best_win = Some(insts);
                if target_n == prep.n_max_strict {
                    break;
                }
                target_n += 1;
                cur_seed = cur_seed.wrapping_add(1);
                continue;
            }
        }
        // Multi-seed restart when initial pass missed within remaining budget on low-n sets
        if Instant::now() + Duration::from_millis(260) < deadline && cur_seed == seed {
            cur_seed = cur_seed.wrapping_add(1);
            let seeds2 = solve_extended_jostle_seeds_with_seed(
                prep,
                cells,
                target_n,
                sheet_l * 1.14,
                cur_seed,
                deadline,
            );
            if let Some((mx, insts)) = seeds2.into_iter().next() {
                if mx <= sheet_l {
                    best_win = Some(insts);
                    if target_n == prep.n_max_strict {
                        break;
                    }
                    target_n += 1;
                    continue;
                }
            }
        }
        break;
    }
    best_win
}

/// Repacks a vacated subset of pieces `(piece_idx, spec_idx, set_id)` inside `[x_lo, active_length] x [0, W]`
/// against `fixed_obs` using paired `(A+B)` / `180°` macro-bricks and continuous Skyline BLF.
/// Returns `Some(Vec<(piece_idx, PlacedInstance)>)` only when ALL vacated pieces fit with zero overlap!
#[allow(clippy::too_many_arguments)]
pub fn recreate_window_skyline(
    prep: &PreparedProblem,
    cells: &[Vec<LatticeCell>],
    fixed_obs: &[PlacedInstance],
    ruined_items: &[(usize, usize, usize)], // `(state_idx, spec_idx, set_id)`
    x_lo: f64,
    active_length: f64,
    safe_gap: f64,
    variant_seed: usize,
    deadline: Instant,
) -> Option<Vec<(usize, PlacedInstance)>> {
    if ruined_items.is_empty() || Instant::now() >= deadline {
        return None;
    }
    let sheet_w = prep.problem.width;
    let mut demand = vec![0usize; prep.pieces.len()];
    let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); prep.pieces.len()];
    for &(st_idx, sp, sid) in ruined_items {
        demand[sp] += 1;
        buckets[sp].push((st_idx, sid));
    }

    let decomp_mode = variant_seed % 4;
    let mut bricks =
        decompose_demand_into_bricks(prep, cells, &demand, decomp_mode, safe_gap);
    bricks.sort_by(|a, b| {
        a.is_small
            .cmp(&b.is_small)
            .then_with(|| match variant_seed % 2 {
                0 => b.solid_area.total_cmp(&a.solid_area),
                _ => b.max_dim.total_cmp(&a.max_dim),
            })
    });

    let total_cap = fixed_obs.len() + ruined_items.len() + 16;
    let mut placed = fixed_obs.to_vec();
    placed.reserve(ruined_items.len());
    let mut grid = SpatialIndex::new(active_length + 200.0, sheet_w, 120.0, total_cap);
    let mut sky = [x_lo.max(0.0); SKY_BINS];
    let mut cur_mx = x_lo.max(0.0);
    for (idx, inst) in placed.iter().enumerate() {
        grid.upsert(idx, inst.aabb);
        if inst.aabb.min_x <= active_length {
            update_skyline_left(&mut sky, inst, sheet_w);
            if inst.aabb.max_x > cur_mx {
                cur_mx = inst.aabb.max_x;
            }
        }
    }

    let mut cands = Vec::with_capacity(64);
    let mut ys_buf = Vec::with_capacity(32);
    let base_len = fixed_obs.len();
    let x_start = if x_lo > 200.0 { (x_lo - 100.0).max(1e-4) } else { x_lo.max(1e-4) };

    for (bi, brick) in bricks.iter().enumerate() {
        if (bi & 7) == 0 && Instant::now() >= deadline {
            return None;
        }
        if !place_brick_left_gravity(
            prep,
            brick,
            variant_seed % 3,
            (variant_seed + bi) % 2 == 1,
            true,
            x_start,
            active_length,
            cur_mx,
            &mut sky,
            &mut placed,
            &mut grid,
            &mut cands,
            &mut ys_buf,
            safe_gap,
        ) {
            return None;
        }
        for inst in &placed[(placed.len() - brick.orients[0].members.len())..] {
            if inst.aabb.max_x > cur_mx {
                cur_mx = inst.aabb.max_x;
            }
        }
    }

    let mut reassigned = Vec::with_capacity(ruined_items.len());
    for mut inst in placed.into_iter().skip(base_len) {
        let (st_idx, orig_sid) = buckets[inst.spec_idx].pop()?;
        inst.set_id = orig_sid;
        reassigned.push((st_idx, inst));
    }
    if reassigned.len() != ruined_items.len() {
        return None;
    }
    Some(reassigned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_problem_str;
    use crate::solver::instances_to_solution;
    use crate::solver::lattice::compute_all_lattice_cells;
    use crate::verifier::verify_solution;

    #[test]
    fn arc_stack_doubles_curved_collar_bounding_box_fill() {
        // Curved C-collar (`320 mm` chord, `24 mm` band thickness, `65 mm` arch sag -> solo fill ~ 0.30)
        let mut verts = Vec::new();
        let n = 20usize;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            verts.push([320.0 * t, 65.0 * 4.0 * t * (1.0 - t)]);
        }
        for i in (0..=n).rev() {
            let t = i as f64 / n as f64;
            verts.push([320.0 * t, 65.0 * 4.0 * t * (1.0 - t) + 24.0]);
        }
        let prob_json = serde_json::json!({
            "L": 6000,
            "W": 1500,
            "pieces": [{"id": "COLLAR", "quantity": 6, "vertices": verts}]
        })
        .to_string();
        let prob = read_problem_str(&prob_json).unwrap();
        let prep = PreparedProblem::new(prob);
        let brick = build_arc_stack_brick(&prep, 0, 6, 1.001)
            .expect("must bundle 6 curved collars into nested spoon brick");
        assert!(
            brick.fill > 0.62,
            "expected nested 6-collar stack fill > 0.62 (vs ~0.30 solo), got {:.3}",
            brick.fill
        );
    }

    #[test]
    fn skyline_jostle_packs_chiral_and_multi_type_garment_sets_compactly() {
        // Multi-type chiral garment problem (`L_LEG`, mirror `R_LEG`, `BODICE`, `POCKET`)
        let json = r#"{
            "L": 6000, "W": 1500,
            "pieces": [
                {"id": "L_LEG", "quantity": 2, "vertices": [[0,0],[320,0],[320,114],[122,122],[114,300],[0,300]]},
                {"id": "R_LEG", "quantity": 2, "vertices": [[0,0],[114,0],[122,178],[320,186],[320,300],[0,300]]},
                {"id": "BODICE", "quantity": 2, "vertices": [[0,0],[420,0],[420,170],[0,170]]},
                {"id": "POCKET", "quantity": 2, "vertices": [[0,0],[80,0],[80,65],[0,65]]}
            ]
        }"#;
        let prob = read_problem_str(json).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        assert!(
            !prep.peer_pairs.is_empty(),
            "must discover chiral L_LEG + R_LEG peer pair"
        );
        let cells = compute_all_lattice_cells(&prep, Instant::now() + Duration::from_secs(1));
        let insts = solve_jostle_metaheuristic(
            &prep,
            &cells,
            0,
            42,
            Instant::now() + Duration::from_secs(2),
        )
        .expect("jostle metaheuristic must produce valid multi-set layout");
        let sol = instances_to_solution(&prep, &insts);
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid && rep.utilization > 0.80, "util={:.3} errs={:?}", rep.utilization, rep.errors);
    }
}
