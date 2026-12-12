//! Stage 1A (`tiling.rs`): Periodic Interlocking Strip Tiling over multi-set blocks
//! with pitch-minimizing local search, 180-degree self-pairs, and asymmetric pocket mates.

use std::time::{Duration, Instant};

use crate::geom::{Aabb, RigidTransform, Vec2};
use crate::model::RotationPolicy;
use crate::solver::{
    build_instance, chunk_pair_clear_dx, instance_inside_sheet, instances_violate_gap,
    translate_instance, PlacedInstance, PreparedProblem, STAGE1_SAFE_GAP,
};
use crate::spatial::SpatialIndex;

/// Runs Periodic Interlocking Strip Tiling across block multiplicities:
/// 1. Packs `k` complete sets into a compact strip along +x within [0, L] x [0, W], searching
///    multiple piece orderings/orientations to directly minimize periodic interlocking `pitch`.
/// 2. Binary-searches the minimum interlocking pitch `dx` across all overlapping periodic copies.
/// 3. Replicates `m` periodic copies along L = 6000 mm, then greedily packs extra complete sets in the right tail.
pub fn solve_periodic_tiling(
    prep: &PreparedProblem,
    angle_stride: usize,
    deadline: Instant,
) -> Vec<PlacedInstance> {
    if prep.n_max_strict == 0 || Instant::now() >= deadline {
        return Vec::new();
    }
    let ratio = prep.problem.set_area() / prep.problem.sheet_area().max(1.0);
    let mut ks = vec![1usize];
    if prep.n_max_strict >= 2 && ratio < 0.35 {
        ks.push(2);
    }
    if prep.n_max_strict >= 3 && ratio < 0.20 {
        ks.push(3);
    }
    if prep.n_max_strict >= 4 && ratio < 0.14 {
        ks.push(4);
    }
    if prep.n_max_strict >= 5 && ratio < 0.11 && prep.pieces_per_set <= 20 {
        ks.push(5);
    }
    if prep.n_max_strict >= 12 && ratio < 0.085 && prep.pieces_per_set <= 16 {
        ks.push(6);
    }
    // For tiny-piece high-multiplicity sets (e.g. R1+C1, buttons), add a width-filling column block
    if prep.n_max_strict >= 60 && ratio < 0.016 && prep.pieces_per_set <= 12 {
        let max_k_by_pieces = (64 / prep.pieces_per_set.max(1)).max(5);
        let k_fill = ((0.095 / ratio.max(1e-4)).round() as usize)
            .clamp(5, 18)
            .min(max_k_by_pieces)
            .min(prep.n_max_strict);
        if k_fill > 4 {
            ks.push(k_fill);
        }
    }
    // Run k = 1 quick baseline first so Stage 1A is NEVER empty even on heavy 40-piece x 256v sets,
    // then evaluate multi-set blocks (largest k first) with fair per-k budgets so k = 4 never starves k = 3, 2.
    ks.reverse();
    if let Some(pos1) = ks.iter().position(|&x| x == 1) {
        if pos1 > 0 {
            ks.remove(pos1);
            ks.insert(0, 1);
        }
    }

    // Stores `(periodic_sets, used_max_x, pitch, unrolled_prefix_layout)`
    let mut best_periodic: Option<(usize, f64, f64, Vec<PlacedInstance>)> = None;

    for (k_idx, &k) in ks.iter().enumerate() {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let rem_ks = (ks.len() - k_idx).max(1) as u32;
        let fair_slice = deadline.saturating_duration_since(now) / rem_ks;
        let k_deadline = (now + fair_slice.max(Duration::from_millis(320))).min(deadline);

        let max_variants = if k > 6 {
            2usize
        } else if k * prep.pieces_per_set <= 80 {
            4usize
        } else {
            3usize
        };
        for variant in 0..max_variants {
            let v_now = Instant::now();
            if v_now >= k_deadline {
                break;
            }
            let rem_vars = (max_variants - variant).max(1) as u32;
            let rem_dur = k_deadline.saturating_duration_since(v_now);
            let v_deadline = if variant == 0 {
                k_deadline
            } else {
                let v_slice = rem_dur / rem_vars;
                (v_now + v_slice.max(Duration::from_millis(90))).min(k_deadline)
            };

            let Some(block) =
                pack_compact_block_variant(prep, k, angle_stride, variant, &[], v_deadline)
            else {
                continue;
            };
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for inst in &block {
                min_x = min_x.min(inst.aabb.min_x);
                max_x = max_x.max(inst.aabb.max_x);
            }
            let block_span = (max_x - min_x).max(1.0);
            if max_x > prep.problem.length {
                continue;
            }

            let area_min_pitch =
                ((k as f64) * prep.problem.set_area() / prep.problem.width.max(1.0)) * 0.94;
            let lo_bound = area_min_pitch.max(1.0).min(block_span);
            let hi_bound = block_span + STAGE1_SAFE_GAP + 0.05;

            let pitch = if max_x + lo_bound <= prep.problem.length && k < prep.n_max_strict {
                find_interlocking_pitch(prep, &block, block_span, lo_bound, hi_bound, deadline)
            } else {
                hi_bound
            };

            let mut copies = 1usize;
            while (copies * k) < prep.n_max_strict {
                let shift_x = (copies as f64) * pitch;
                if max_x + shift_x <= prep.problem.length - 1e-6 {
                    copies += 1;
                } else {
                    break;
                }
            }
            let periodic_sets = copies * k;
            let used_max_x = max_x + ((copies - 1) as f64) * pitch;

            if best_periodic.as_ref().is_none_or(|(bs, bx, bp, _)| {
                (periodic_sets, -used_max_x, -pitch) > (*bs, -*bx, -*bp)
            }) {
                let mut layout = Vec::with_capacity(copies * block.len());
                for c in 0..copies {
                    let shift_x = (c as f64) * pitch;
                    let set_offset = c * k;
                    for inst in &block {
                        layout.push(translate_instance(
                            inst,
                            set_offset + inst.set_id,
                            Vec2::new(shift_x, 0.0),
                        ));
                    }
                }
                best_periodic = Some((periodic_sets, used_max_x, pitch, layout));
            }

            // Double-contour steady-state periodic continuation:
            // Pack `block1` directly into `block`'s jagged right contour so both left and right
            // boundaries of `block1` interlock as matching staircases instead of hitting a flat x = 0 wall!
            if k <= 4
                && prep.n_max_strict <= 90
                && 2 * k <= prep.n_max_strict
                && Instant::now() + Duration::from_millis(45) < v_deadline
            {
                if let Some(block1) =
                    pack_compact_block_variant(prep, k, angle_stride, variant, &block, v_deadline)
                {
                    let mut b1_min_x = f64::INFINITY;
                    let mut b1_max_x = f64::NEG_INFINITY;
                    for inst in &block1 {
                        b1_min_x = b1_min_x.min(inst.aabb.min_x);
                        b1_max_x = b1_max_x.max(inst.aabb.max_x);
                    }
                    let span1 = (b1_max_x - b1_min_x).max(1.0);
                    if b1_max_x <= prep.problem.length {
                        let lo1 = area_min_pitch.max(1.0).min(span1);
                        let hi1 = span1 + STAGE1_SAFE_GAP + 0.05;
                        let mut pitch1 =
                            find_interlocking_pitch(prep, &block1, span1, lo1, hi1, deadline);
                        // Ensure shifted copies c = 1, 2 of `block1` also stay clear of `block0`
                        while blocks_conflict_at_shift(prep, &block, &block1, pitch1)
                            && pitch1 < span1 + STAGE1_SAFE_GAP + 4.0
                        {
                            if Instant::now() >= deadline {
                                break;
                            }
                            pitch1 += 3.0;
                        }
                        if !blocks_conflict_at_shift(prep, &block, &block1, pitch1) {
                            let mut copies1 = 1usize; // c = 0 is `block1` itself (already valid with `block`)
                            while ((1 + copies1) * k) < prep.n_max_strict {
                                let sx = (copies1 as f64) * pitch1;
                                if b1_max_x + sx <= prep.problem.length - 1e-6 {
                                    copies1 += 1;
                                } else {
                                    break;
                                }
                            }
                            let p_sets2 = (1 + copies1) * k;
                            let u_max2 = max_x.max(b1_max_x + ((copies1 - 1) as f64) * pitch1);
                            if best_periodic.as_ref().is_none_or(|(bs, bx, bp, _)| {
                                (p_sets2, -u_max2, -pitch1) > (*bs, -*bx, -*bp)
                            }) {
                                let mut layout =
                                    Vec::with_capacity((1 + copies1) * block.len());
                                layout.extend_from_slice(&block);
                                for c in 0..copies1 {
                                    let sx = (c as f64) * pitch1;
                                    let set_off = (1 + c) * k;
                                    for inst in &block1 {
                                        layout.push(translate_instance(
                                            inst,
                                            set_off + inst.set_id,
                                            Vec2::new(sx, 0.0),
                                        ));
                                    }
                                }
                                best_periodic = Some((p_sets2, u_max2, pitch1, layout));
                            }
                        }
                    }
                }
            }
        }
    }

    let Some((periodic_sets, _, _, mut best_layout)) = best_periodic else {
        return Vec::new();
    };
    best_layout.reserve(prep.pieces_per_set * 3);

    let mut total_sets = periodic_sets;
    while total_sets < prep.n_max_strict && Instant::now() < deadline {
        if let Some(next_set) =
            try_append_one_tail_set(prep, &best_layout, total_sets + 1, angle_stride, deadline)
        {
            best_layout.extend(next_set);
            total_sets += 1;
        } else {
            break;
        }
    }

    best_layout
}

/// Fast compact `k`-set block builder exposed to Stage 2 `PeriodicBlock` worker as a warm start.
pub(crate) fn pack_compact_block_seed(
    prep: &PreparedProblem,
    k_sets: usize,
    seed_hint: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    pack_compact_block_variant(prep, k_sets, seed_hint, seed_hint % 3, &[], deadline)
}

fn blocks_conflict_at_shift(
    prep: &PreparedProblem,
    prefix: &[PlacedInstance],
    block1: &[PlacedInstance],
    dx: f64,
) -> bool {
    for m in [1usize, 2usize] {
        let s = dx * (m as f64);
        for b in block1 {
            let shifted_aabb = Aabb {
                min_x: b.aabb.min_x + s,
                min_y: b.aabb.min_y,
                max_x: b.aabb.max_x + s,
                max_y: b.aabb.max_y,
            };
            let mut sb_opt: Option<PlacedInstance> = None;
            for a in prefix {
                if !a.aabb.expanded(STAGE1_SAFE_GAP).intersects(shifted_aabb) {
                    continue;
                }
                let sb =
                    sb_opt.get_or_insert_with(|| translate_instance(b, b.set_id, Vec2::new(s, 0.0)));
                if instances_violate_gap(a, sb, prep, STAGE1_SAFE_GAP) {
                    return true;
                }
            }
        }
    }
    false
}

fn find_interlocking_pitch(
    prep: &PreparedProblem,
    block: &[PlacedInstance],
    block_span: f64,
    mut lo: f64,
    mut hi: f64,
    deadline: Instant,
) -> f64 {
    let shift_conflicts = |dx: f64| -> bool {
        let max_mult = ((block_span / dx.max(1.0)).ceil() as usize).clamp(1, 8);
        for m in 1..=max_mult {
            let s = dx * (m as f64);
            for b in block {
                let shifted_aabb = Aabb {
                    min_x: b.aabb.min_x + s,
                    min_y: b.aabb.min_y,
                    max_x: b.aabb.max_x + s,
                    max_y: b.aabb.max_y,
                };
                let mut shifted_opt: Option<PlacedInstance> = None;
                for a in block {
                    if !a.aabb.expanded(STAGE1_SAFE_GAP).intersects(shifted_aabb) {
                        continue;
                    }
                    let sb = shifted_opt
                        .get_or_insert_with(|| translate_instance(b, b.set_id, Vec2::new(s, 0.0)));
                    if instances_violate_gap(a, sb, prep, STAGE1_SAFE_GAP) {
                        return true;
                    }
                }
            }
        }
        false
    };

    while shift_conflicts(hi) && hi < block_span * 2.0 + 10.0 {
        if Instant::now() >= deadline {
            return block_span + STAGE1_SAFE_GAP + 1.0;
        }
        hi += 2.0;
    }
    for _ in 0..18 {
        if Instant::now() >= deadline {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if shift_conflicts(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi + 1e-4
}

#[inline]
fn angle_close(a: f64, b: f64) -> bool {
    let d = (a - b).abs().rem_euclid(std::f64::consts::TAU);
    d < 0.02 || (std::f64::consts::TAU - d) < 0.02
}

fn pack_compact_block_variant(
    prep: &PreparedProblem,
    k_sets: usize,
    angle_stride: usize,
    variant: usize,
    prefix_obstacles: &[PlacedInstance],
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    let mut items: Vec<(usize, usize)> = Vec::with_capacity(k_sets * prep.pieces_per_set);
    for sid in 1..=k_sets {
        for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
            for _ in 0..sp.quantity {
                items.push((spec_idx, sid));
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
    items.sort_by(|a, b| {
        let da = nest_depth[a.0];
        let db = nest_depth[b.0];
        let pa = &prep.pieces[a.0];
        let pb = &prep.pieces[b.0];
        let ka = match variant % 3 {
            0 => pa.area,
            1 => pa.bounding_radius * pa.bounding_radius,
            _ => pa.area * 0.65 + pa.bounding_radius * 50.0,
        };
        let kb = match variant % 3 {
            0 => pb.area,
            1 => pb.bounding_radius * pb.bounding_radius,
            _ => pb.area * 0.65 + pb.bounding_radius * 50.0,
        };
        da.cmp(&db)
            .then_with(|| kb.partial_cmp(&ka).unwrap())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    // Swap the top two distinct root-level piece groups on variants >= 3 to escape greedy first-piece traps
    if variant >= 3 && items.len() >= 2 && nest_depth[items[0].0] == 0 {
        let first_spec = items[0].0;
        if let Some(pos) = items
            .iter()
            .position(|x| x.0 != first_spec && nest_depth[x.0] == 0)
        {
            items.swap(0, pos);
        }
    }

    // Variant 0 keeps fast tight-column alpha (protects tiny-piece sets like R1+C1),
    // while variants 1..3 explore horizontal grain (alpha = -0.03..0.40) + full pairing!
    let use_pairs = variant != 1;
    let alpha = if k_sets > 6 {
        0.95
    } else {
        match variant % 4 {
            0 => 0.90,
            1 => -0.03,
            2 => 0.05,
            _ => 0.35,
        }
    };
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let margin = 1e-4;
    let prefix_len = prefix_obstacles.len();
    let total_cap = prefix_len + items.len();
    let mut placed: Vec<PlacedInstance> = Vec::with_capacity(total_cap);
    let mut grid =
        SpatialIndex::new(prep.problem.length, prep.problem.width, 120.0, total_cap + 4);
    let mut min_search_x = 0.0_f64;
    if !prefix_obstacles.is_empty() {
        let mut p_max_x = 0.0_f64;
        for (i, obs) in prefix_obstacles.iter().enumerate() {
            p_max_x = p_max_x.max(obs.aabb.max_x);
            grid.upsert(i, obs.aabb);
            placed.push(obs.clone());
        }
        min_search_x = (p_max_x - 520.0).max(0.0);
    }
    let mut cands = Vec::with_capacity(32);
    let mut open_self_anchor: Vec<Option<(Vec2, f64, bool)>> = vec![None; prep.pieces.len()];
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
    let mut rem_spec_counts: Vec<usize> = prep
        .problem
        .pieces
        .iter()
        .map(|p| p.quantity * k_sets)
        .collect();

    let mut skip_next = false;
    for (idx, &(spec_idx, set_id)) in items.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        let rem_including_this = rem_spec_counts[spec_idx];
        rem_spec_counts[spec_idx] = rem_spec_counts[spec_idx].saturating_sub(1);
        if (idx & 7) == 0 && Instant::now() >= deadline {
            return None;
        }
        let pp = &prep.pieces[spec_idx];

        // 1. Asymmetric pocket-mate placement inside an already-placed concave host
        if use_pairs {
            if !pp.pocket_slots.is_empty() || pp.pocket_mate.is_some() {
                let hosts = &mut open_pocket_hosts[spec_idx];
                let mut matched_idx = None;
                let mut chosen_guest = None;
                for (hi, &(h_center, h_theta, slot_idx)) in hosts.iter().enumerate() {
                    let pm = if slot_idx < pp.pocket_slots.len() {
                        &pp.pocket_slots[slot_idx]
                    } else if let Some(ref p0) = pp.pocket_mate {
                        p0
                    } else {
                        continue;
                    };
                    let opt_cfg = if angle_close(h_theta, pm.host_theta) {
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
                    if let Some((rot_off, g_theta)) = opt_cfg {
                        let g_pos = h_center + rot_off;
                        let cand = build_instance(
                            prep,
                            spec_idx,
                            set_id,
                            RigidTransform::around_pivot(g_theta, pp.pivot, g_pos),
                        );
                        if is_valid_placement(
                            &cand,
                            &placed,
                            &mut grid,
                            &mut cands,
                            prep,
                            margin,
                            STAGE1_SAFE_GAP,
                        ) {
                            matched_idx = Some(hi);
                            chosen_guest = Some(cand);
                            break;
                        }
                    }
                }
                if let (Some(hi), Some(inst)) = (matched_idx, chosen_guest) {
                    hosts.swap_remove(hi);
                    // Transitive Russian-doll nesting: if this guest is itself a concave host, expose its cavities!
                    push_host_slots(spec_idx, inst.world_center, inst.tf.theta, &mut open_pocket_hosts);
                    grid.upsert(placed.len(), inst.aabb);
                    placed.push(inst);
                    continue;
                }
            }

            // 1b. Atomic 2-Piece Reciprocal Self-Pair placement using combined height/width
            if open_self_anchor[spec_idx].is_none()
                && idx + 1 < items.len()
                && items[idx + 1].0 == spec_idx
            {
                if let Some(tpl) = &pp.self_pair {
                    if !angle_close(tpl.partner_theta, tpl.base_theta)
                        && tpl.efficiency_gain > 0.045
                    {
                        let set_id_b = items[idx + 1].1;
                        if let Some((inst_a, inst_b)) = place_atomic_pair_leftmost(
                            prep,
                            spec_idx,
                            set_id,
                            set_id_b,
                            tpl,
                            min_search_x,
                            alpha,
                            &placed,
                            &mut grid,
                            &mut cands,
                        ) {
                            push_host_slots(
                                spec_idx,
                                inst_a.world_center,
                                inst_a.tf.theta,
                                &mut open_pocket_hosts,
                            );
                            push_host_slots(
                                spec_idx,
                                inst_b.world_center,
                                inst_b.tf.theta,
                                &mut open_pocket_hosts,
                            );
                            grid.upsert(placed.len(), inst_a.aabb);
                            placed.push(inst_a);
                            grid.upsert(placed.len(), inst_b.aabb);
                            placed.push(inst_b);
                            rem_spec_counts[spec_idx] = rem_spec_counts[spec_idx].saturating_sub(1);
                            skip_next = true;
                            continue;
                        }
                    }
                }
            }

            // 2. Exact Self-Interlocking Pair placement (180-deg reciprocal OR 0-deg spoon-stacking chain)
            if let (Some(tpl), Some((anchor_piv, anchor_mx, anchor_was_partner))) =
                (&pp.self_pair, open_self_anchor[spec_idx])
            {
                let is_parallel_0 = angle_close(tpl.partner_theta, tpl.base_theta);
                let p_theta = if is_parallel_0 || !anchor_was_partner {
                    tpl.partner_theta
                } else {
                    tpl.base_theta
                };
                let signs: &[f64] = if is_parallel_0 {
                    &[1.0, -1.0]
                } else if !anchor_was_partner {
                    &[1.0]
                } else {
                    &[-1.0]
                };
                let mut pair_inst = None;
                let max_pair_reach = tpl.combined_aabb.width() * 0.65 + 48.0;
                't_sign: for &sign in signs {
                    let base_target = anchor_piv + tpl.rel_offset * sign;
                    let base_cand = build_instance(
                        prep,
                        spec_idx,
                        set_id,
                        RigidTransform::around_pivot(p_theta, pp.pivot, base_target),
                    );
                    let left_fix = if base_cand.aabb.min_x < margin + 1e-5 {
                        (margin + 1e-4) - base_cand.aabb.min_x
                    } else {
                        0.0
                    };
                    for &dy_n in &[0.0_f64, 1.2, -1.2] {
                        for &dx_n in &[0.0_f64, -3.5, 1.5, 3.5, 6.5, 10.5] {
                            let target = Vec2::new(
                                base_target.x + left_fix + dx_n,
                                base_target.y + dy_n,
                            );
                            let cand = if (left_fix + dx_n).abs() < 1e-9 && dy_n.abs() < 1e-9 {
                                base_cand.clone()
                            } else {
                                translate_instance(
                                    &base_cand,
                                    set_id,
                                    Vec2::new(left_fix + dx_n, dy_n),
                                )
                            };
                            if cand.aabb.max_x <= anchor_mx + max_pair_reach
                                && is_valid_placement(
                                    &cand,
                                    &placed,
                                    &mut grid,
                                    &mut cands,
                                    prep,
                                    margin,
                                    STAGE1_SAFE_GAP,
                                )
                            {
                                pair_inst = Some((target, cand));
                                break 't_sign;
                            }
                        }
                    }
                }
                if let Some((_, inst)) = pair_inst {
                    open_self_anchor[spec_idx] = if is_parallel_0 {
                        Some((inst.world_center, inst.aabb.max_x, false))
                    } else {
                        None
                    };
                    push_host_slots(
                        spec_idx,
                        inst.world_center,
                        inst.tf.theta,
                        &mut open_pocket_hosts,
                    );
                    grid.upsert(placed.len(), inst.aabb);
                    placed.push(inst);
                    continue;
                }
                // Clear blocked anchor so this piece becomes a fresh valid anchor!
                open_self_anchor[spec_idx] = None;
            }
        }

        let lock_pair_ang = use_pairs
            && open_self_anchor[spec_idx].is_none()
            && rem_including_this >= 2
            && pp
                .self_pair
                .as_ref()
                .is_some_and(|sp| sp.efficiency_gain > 0.055);
        let inst = place_leftmost_exact(
            prep,
            spec_idx,
            set_id,
            min_search_x,
            alpha,
            lock_pair_ang,
            &placed,
            &mut grid,
            &mut cands,
            angle_stride + variant * 3 + idx,
        )?;
        if use_pairs {
            if let Some(tpl) = &pp.self_pair {
                if angle_close(inst.tf.theta, tpl.base_theta) {
                    open_self_anchor[spec_idx] =
                        Some((inst.world_center, inst.aabb.max_x, false));
                } else if continuous && angle_close(inst.tf.theta, tpl.partner_theta) {
                    open_self_anchor[spec_idx] =
                        Some((inst.world_center, inst.aabb.max_x, true));
                }
            }
            push_host_slots(
                spec_idx,
                inst.world_center,
                inst.tf.theta,
                &mut open_pocket_hosts,
            );
        }
        grid.upsert(placed.len(), inst.aabb);
        placed.push(inst);
    }
    if prefix_len > 0 {
        Some(placed.split_off(prefix_len))
    } else {
        Some(placed)
    }
}

fn try_append_one_tail_set(
    prep: &PreparedProblem,
    existing: &[PlacedInstance],
    new_set_id: usize,
    angle_stride: usize,
    deadline: Instant,
) -> Option<Vec<PlacedInstance>> {
    let mut items: Vec<usize> = Vec::with_capacity(prep.pieces_per_set);
    for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
        for _ in 0..sp.quantity {
            items.push(spec_idx);
        }
    }
    items.sort_by(|&a, &b| prep.pieces[b].area.partial_cmp(&prep.pieces[a].area).unwrap());

    let cap = existing.len() + items.len() + 2;
    let mut all: Vec<PlacedInstance> = Vec::with_capacity(cap);
    let mut grid = SpatialIndex::new(prep.problem.length, prep.problem.width, 120.0, cap);
    let mut max_existing_x = 0.0_f64;
    for (i, inst) in existing.iter().enumerate() {
        max_existing_x = max_existing_x.max(inst.aabb.max_x);
        grid.upsert(i, inst.aabb);
        all.push(inst.clone());
    }
    let start_x = (max_existing_x - 350.0).max(0.0);
    let mut cands = Vec::with_capacity(32);
    let mut added = Vec::with_capacity(items.len());

    for (step, &spec_idx) in items.iter().enumerate() {
        if (step & 3) == 0 && Instant::now() >= deadline {
            return None;
        }
        let inst = place_leftmost_exact(
            prep,
            spec_idx,
            new_set_id,
            start_x,
            0.95,
            false,
            &all,
            &mut grid,
            &mut cands,
            angle_stride + step,
        )?;
        grid.upsert(all.len(), inst.aabb);
        all.push(inst.clone());
        added.push(inst);
    }
    Some(added)
}

#[allow(clippy::too_many_arguments)]
fn place_atomic_pair_leftmost(
    prep: &PreparedProblem,
    spec_idx: usize,
    set_id_a: usize,
    set_id_b: usize,
    tpl: &crate::solver::pair::SelfPairTemplate,
    min_search_x: f64,
    alpha: f64,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
) -> Option<(PlacedInstance, PlacedInstance)> {
    let pp = &prep.pieces[spec_idx];
    let l = prep.problem.length;
    let w = prep.problem.width;
    let margin = 1e-4;
    let pad = margin + 1e-6;
    let proto_a = build_instance(
        prep,
        spec_idx,
        set_id_a,
        RigidTransform::around_pivot(tpl.base_theta, pp.pivot, Vec2::ZERO),
    );
    let proto_b = build_instance(
        prep,
        spec_idx,
        set_id_b,
        RigidTransform::around_pivot(tpl.partner_theta, pp.pivot, Vec2::ZERO),
    );
    let c_min_x = proto_a.aabb.min_x.min(proto_b.aabb.min_x + tpl.rel_offset.x);
    let c_max_x = proto_a.aabb.max_x.max(proto_b.aabb.max_x + tpl.rel_offset.x);
    let c_min_y = proto_a.aabb.min_y.min(proto_b.aabb.min_y + tpl.rel_offset.y);
    let c_max_y = proto_a.aabb.max_y.max(proto_b.aabb.max_y + tpl.rel_offset.y);
    let comb_w = (c_max_x - c_min_x).max(1.0);
    let comb_h = (c_max_y - c_min_y).max(1.0);
    if comb_h <= proto_a.aabb.height() * 1.15 || comb_w + 2.0 * pad > l || comb_h + 2.0 * pad > w {
        return None;
    }
    let off_x = -c_min_x + pad;
    let off_y = -c_min_y + pad;
    let max_x0 = (l - comb_w - 2.0 * pad).max(0.0);
    let max_y0 = (w - comb_h - 2.0 * pad).max(0.0);
    let y_steps = 20usize;
    let flush_tol = ((max_y0 / (y_steps as f64)) * 0.90).max(48.0);
    let mut cand_ys: Vec<f64> = Vec::with_capacity(y_steps + 14);
    let push_y = |list: &mut Vec<f64>, val: f64, tol: f64| {
        if val >= 0.0 && val <= max_y0 && !list.iter().any(|&e| (e - val).abs() <= tol) {
            list.push(val);
        }
    };
    push_y(&mut cand_ys, 0.0, 0.5);
    for inst in placed.iter().rev().take(16) {
        push_y(
            &mut cand_ys,
            inst.aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4,
            2.5,
        );
        push_y(
            &mut cand_ys,
            inst.aabb.min_y - comb_h - STAGE1_SAFE_GAP - margin - 5e-4,
            2.5,
        );
    }
    for yi in 0..=y_steps {
        let yg = if max_y0 <= 1e-6 {
            0.0
        } else {
            max_y0 * (yi as f64) / (y_steps as f64)
        };
        push_y(&mut cand_ys, yg, 3.0);
    }

    let pair_ok =
        |tx: f64, ty: f64, g_ref: &mut SpatialIndex, cb: &mut Vec<usize>| -> bool {
            let pa = Vec2::new(tx + off_x, ty + off_y);
            let pb = pa + tpl.rel_offset;
            let ca = translate_instance(&proto_a, set_id_a, pa);
            if !is_valid_placement(&ca, placed, g_ref, cb, prep, margin, STAGE1_SAFE_GAP) {
                return false;
            }
            let c_b = translate_instance(&proto_b, set_id_b, pb);
            is_valid_placement(&c_b, placed, g_ref, cb, prep, margin, STAGE1_SAFE_GAP)
        };

    let mut best_spot: Option<(f64, f64, f64, f64)> = None;
    for &y0 in &cand_ys {
        let mut x0 = min_search_x;
        let mut spot: Option<(f64, f64)> = None;
        for _ in 0..64 {
            if x0 > max_x0 {
                break;
            }
            let eff_a = if x0 > l - 560.0 { 1.0 } else { alpha.max(0.0) };
            if let Some((bs, _, _, _)) = &best_spot {
                if x0 + eff_a * comb_w >= *bs + 36.0 {
                    break;
                }
            }
            let pa = Vec2::new(x0 + off_x, y0 + off_y);
            let pb = pa + tpl.rel_offset;
            let ca = translate_instance(&proto_a, set_id_a, pa);
            let cb = translate_instance(&proto_b, set_id_b, pb);
            if !instance_inside_sheet(&ca, prep, margin)
                || !instance_inside_sheet(&cb, prep, margin)
            {
                break;
            }
            grid.query(
                ca.aabb.union(cb.aabb).expanded(STAGE1_SAFE_GAP),
                usize::MAX,
                cands,
            );
            let mut next_x: Option<f64> = None;
            let mut fy_up: Option<f64> = None;
            let mut fy_dn: Option<f64> = None;
            for &nid in cands.iter() {
                let ha = instances_violate_gap(&ca, &placed[nid], prep, STAGE1_SAFE_GAP);
                let hb = instances_violate_gap(&cb, &placed[nid], prep, STAGE1_SAFE_GAP);
                if ha || hb {
                    let mut jmp = 0.0_f64;
                    if ha {
                        jmp = jmp.max(chunk_pair_clear_dx(&ca, &placed[nid], STAGE1_SAFE_GAP));
                    }
                    if hb {
                        jmp = jmp.max(chunk_pair_clear_dx(&cb, &placed[nid], STAGE1_SAFE_GAP));
                    }
                    next_x = Some(next_x.map_or(x0 + jmp + 0.08, |c: f64| c.max(x0 + jmp + 0.08)));
                    let yu = placed[nid].aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4;
                    if yu >= 0.0 && yu <= max_y0 && (yu - y0).abs() <= flush_tol {
                        fy_up = Some(yu);
                    }
                    let yd = placed[nid].aabb.min_y - comb_h - STAGE1_SAFE_GAP - margin - 5e-4;
                    if yd >= 0.0 && yd <= max_y0 && (yd - y0).abs() <= flush_tol {
                        fy_dn = Some(yd);
                    }
                }
            }
            if let Some(nx) = next_x {
                for fy in [fy_up, fy_dn].into_iter().flatten() {
                    if pair_ok(x0, fy, grid, cands) {
                        spot = Some((x0, fy));
                        break;
                    }
                }
                if spot.is_some() {
                    break;
                }
                x0 = nx;
            } else {
                spot = Some((x0, y0));
                break;
            }
        }
        let Some((mut vx, vy)) = spot else {
            continue;
        };
        let mut lx = vx;
        let mut hit = false;
        let mut bs = 22.0_f64;
        for _ in 0..3 {
            let tx = (vx - bs).max(0.0);
            if tx >= vx - 1e-4 {
                break;
            }
            if pair_ok(tx, vy, grid, cands) {
                vx = tx;
                bs *= 2.1;
            } else {
                lx = tx;
                hit = true;
                break;
            }
        }
        if hit {
            for _ in 0..3 {
                let mx = 0.5 * (lx + vx);
                if pair_ok(mx, vy, grid, cands) {
                    vx = mx;
                } else {
                    lx = mx;
                }
            }
        }
        let eff_a = if vx > l - 560.0 { 1.0 } else { alpha.max(0.0) };
        let sx = vx + eff_a * comb_w;
        if best_spot
            .as_ref()
            .is_none_or(|(bx, by, _, _)| (sx, vy) < (*bx, *by))
        {
            best_spot = Some((sx, vy, vx, vy));
        }
    }

    let (_, _, mut gx, mut gy) = best_spot?;
    let mut bx = (gx - 18.0).max(0.0);
    for _ in 0..5 {
        let mx = 0.5 * (bx + gx);
        if pair_ok(mx, gy, grid, cands) {
            gx = mx;
        } else {
            bx = mx;
        }
    }
    let mut by = 0.0_f64;
    let mut hit_y = false;
    let mut ys = 22.0_f64;
    for _ in 0..6 {
        let ty = (gy - ys).max(0.0);
        if (ty - gy).abs() <= 1e-5 {
            break;
        }
        if pair_ok(gx, ty, grid, cands) {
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
            if pair_ok(gx, my, grid, cands) {
                gy = my;
            } else {
                by = my;
            }
        }
    }
    let mut bx2 = (gx - 24.0).max(0.0);
    for _ in 0..5 {
        let mx = 0.5 * (bx2 + gx);
        if pair_ok(mx, gy, grid, cands) {
            gx = mx;
        } else {
            bx2 = mx;
        }
    }
    if pair_ok(gx, gy, grid, cands) {
        let pa = Vec2::new(gx + off_x, gy + off_y);
        let pb = pa + tpl.rel_offset;
        Some((
            translate_instance(&proto_a, set_id_a, pa),
            translate_instance(&proto_b, set_id_b, pb),
        ))
    } else {
        None
    }
}

/// Places a single piece minimizing `max_x` (with bottom/top gravity tie-break) using coarse y-lanes
/// followed by exact continuous binary-search sliding along -x and -y/+y to `STAGE1_SAFE_GAP`.
#[allow(clippy::too_many_arguments)]
fn place_leftmost_exact(
    prep: &PreparedProblem,
    spec_idx: usize,
    set_id: usize,
    min_search_x: f64,
    alpha: f64,
    lock_pair_ang: bool,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    seed_hint: usize,
) -> Option<PlacedInstance> {
    let pp = &prep.pieces[spec_idx];
    let l = prep.problem.length;
    let w = prep.problem.width;
    let margin = 1e-4;

    // Fast scan across angles x lanes (4-step coarse -x check), then full 3-axis pocket tuck ONCE on the winner!
    let mut best_cand: Option<(f64, f64, PlacedInstance, f64, f64, f64, f64, f64, bool)> = None;
    let n_ang = pp.candidate_angles.len();
    let mut angles: Vec<f64> = Vec::with_capacity(14);
    if let Some(sp) = &pp.self_pair {
        angles.push(sp.base_theta);
        if !angle_close(sp.partner_theta, sp.base_theta) {
            angles.push(sp.partner_theta);
        }
    }
    let heavy_block = placed.len() >= 56;
    let max_ang = if lock_pair_ang && !angles.is_empty() {
        1usize
    } else if heavy_block {
        6usize
    } else {
        10usize
    };
    // Always include primary hull-edge orthogonal orientations first so `seed_hint` never skips 0/90/180/270 deg!
    for &a in pp.candidate_angles.iter().take(4) {
        if angles.len() >= max_ang {
            break;
        }
        if !angles.iter().any(|&b| {
            let d = (a - b).abs();
            d < 0.01 || (std::f64::consts::TAU - d) < 0.01
        }) {
            angles.push(a);
        }
    }
    for ai in 0..n_ang {
        if angles.len() >= max_ang {
            break;
        }
        let a = pp.candidate_angles[(ai + seed_hint) % n_ang];
        if !angles.iter().any(|&b| {
            let d = (a - b).abs();
            d < 0.01 || (std::f64::consts::TAU - d) < 0.01
        }) {
            angles.push(a);
        }
    }

    for &theta in angles.iter().take(max_ang) {
        let proto = build_instance(
            prep,
            spec_idx,
            set_id,
            RigidTransform::around_pivot(theta, pp.pivot, Vec2::ZERO),
        );
        let pw = proto.aabb.width();
        let ph = proto.aabb.height();
        let pad = margin + 1e-6;
        if pw + 2.0 * pad > l || ph + 2.0 * pad > w {
            continue;
        }
        let off_x = -proto.aabb.min_x + pad;
        let off_y = -proto.aabb.min_y + pad;
        let max_y0 = (w - ph - 2.0 * pad).max(0.0);

        let y_steps = if heavy_block {
            16usize
        } else if ph < 60.0 {
            28usize
        } else {
            22usize
        };
        let flush_tol = ((max_y0 / (y_steps as f64)) * 0.90).max(48.0);
        let mut cand_ys: Vec<f64> = Vec::with_capacity(y_steps + 16);
        let push_y = |list: &mut Vec<f64>, val: f64, tol: f64| {
            if val >= 0.0 && val <= max_y0 && !list.iter().any(|&e| (e - val).abs() <= tol) {
                list.push(val);
            }
        };
        push_y(&mut cand_ys, 0.0, 0.5);
        if !heavy_block && !placed.is_empty() {
            let start_f = placed.len().saturating_sub(18);
            for inst in &placed[start_f..] {
                push_y(
                    &mut cand_ys,
                    inst.aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4,
                    2.2,
                );
                push_y(
                    &mut cand_ys,
                    inst.aabb.min_y - ph - STAGE1_SAFE_GAP - margin - 5e-4,
                    2.2,
                );
                if cand_ys.len() >= 14 {
                    break;
                }
            }
        }
        for yi in 0..=y_steps {
            let y_grid = if max_y0 <= 1e-6 {
                0.0
            } else {
                max_y0 * (yi as f64) / (y_steps as f64)
            };
            push_y(&mut cand_ys, y_grid, 2.8);
        }

        for &y0 in &cand_ys {
            let cy = y0 + off_y;

            let mut x0 = min_search_x;
            let max_x0 = (l - pw - 2.0 * pad).max(0.0);
            let mut feasible_spot: Option<(f64, f64)> = None;

            for _ in 0..64 {
                if x0 > max_x0 {
                    break;
                }
                let eff_alpha = if x0 > l - 560.0 { 1.0 } else { alpha };
                if let Some((best_score, _, _, _, _, _, _, _, _)) = &best_cand {
                    let prune_slack = pw * (1.0 - eff_alpha).max(0.0) + 36.0;
                    if x0 + eff_alpha * pw >= *best_score + prune_slack {
                        break;
                    }
                }
                let cand =
                    crate::solver::translate_instance(&proto, set_id, Vec2::new(x0 + off_x, cy));
                if !instance_inside_sheet(&cand, prep, margin) {
                    break;
                }
                grid.query(cand.aabb.expanded(STAGE1_SAFE_GAP), usize::MAX, cands);
                let mut next_jump_x: Option<f64> = None;
                let mut flush_y_up: Option<f64> = None;
                let mut flush_y_dn: Option<f64> = None;
                for &nid in cands.iter() {
                    if instances_violate_gap(&cand, &placed[nid], prep, STAGE1_SAFE_GAP) {
                        let jump =
                            chunk_pair_clear_dx(&cand, &placed[nid], STAGE1_SAFE_GAP) + 0.08;
                        next_jump_x =
                            Some(next_jump_x.map_or(x0 + jump, |cur: f64| cur.max(x0 + jump)));
                        let y_up = placed[nid].aabb.max_y + STAGE1_SAFE_GAP - margin + 5e-4;
                        if y_up >= 0.0 && y_up <= max_y0 && (y_up - y0).abs() <= flush_tol {
                            flush_y_up = Some(y_up);
                        }
                        let y_dn =
                            placed[nid].aabb.min_y - ph - STAGE1_SAFE_GAP - margin - 5e-4;
                        if y_dn >= 0.0 && y_dn <= max_y0 && (y_dn - y0).abs() <= flush_tol {
                            flush_y_dn = Some(y_dn);
                        }
                    }
                }
                if let Some(next_x) = next_jump_x {
                    for fy in [flush_y_up, flush_y_dn].into_iter().flatten() {
                        let fc = crate::solver::translate_instance(
                            &proto,
                            set_id,
                            Vec2::new(x0 + off_x, fy + off_y),
                        );
                        if is_valid_placement(&fc, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP)
                        {
                            feasible_spot = Some((x0, fy));
                            break;
                        }
                    }
                    if feasible_spot.is_some() {
                        break;
                    }
                    x0 = next_x;
                } else {
                    feasible_spot = Some((x0, y0));
                    break;
                }
            }

            let Some((valid_x0, valid_y0)) = feasible_spot else {
                continue;
            };

            // Deep doubling backward pocket walk (`24 -> 60 -> 150 -> 330 mm`) + 3-step bisection
            let mut hi_x = valid_x0;
            let mut lo_x = valid_x0;
            let mut hit_obs = false;
            let mut back_step = 24.0_f64;
            for _ in 0..4 {
                let try_x = (hi_x - back_step).max(0.0);
                if try_x >= hi_x - 1e-4 {
                    break;
                }
                let test = crate::solver::translate_instance(
                    &proto,
                    set_id,
                    Vec2::new(try_x + off_x, valid_y0 + off_y),
                );
                if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
                    hi_x = try_x;
                    if hi_x <= 1e-4 {
                        break;
                    }
                    back_step *= 2.2;
                } else {
                    lo_x = try_x;
                    hit_obs = true;
                    break;
                }
            }
            if hit_obs {
                for _ in 0..3 {
                    let mid_x = 0.5 * (lo_x + hi_x);
                    let test = crate::solver::translate_instance(
                        &proto,
                        set_id,
                        Vec2::new(mid_x + off_x, valid_y0 + off_y),
                    );
                    if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP)
                    {
                        hi_x = mid_x;
                    } else {
                        lo_x = mid_x;
                    }
                }
            }

            let eff_alpha = if hi_x > l - 560.0 { 1.0 } else { alpha };
            let rem_w = (w - ph).max(0.0);
            let dead_band_pen =
                if eff_alpha < 0.75 && ph > 260.0 && rem_w > 45.0 && rem_w < 145.0 {
                    32.0
                } else {
                    0.0
                };
            let score_x = hi_x + eff_alpha * pw + dead_band_pen;
            // Pure monotonic bottom-up gravity keeps all remaining Y-space in one contiguous top band
            // instead of splitting W = 1500 with mid-column seams!
            let toward_top = false;
            let wall_dist = valid_y0;
            if best_cand
                .as_ref()
                .is_none_or(|(bx, bw, _, _, _, _, _, _, _)| (score_x, wall_dist) < (*bx, *bw))
            {
                best_cand = Some((
                    score_x, wall_dist, proto.clone(), hi_x, valid_y0, off_x, off_y, max_y0,
                    toward_top,
                ));
            }
        }
    }

    // Full 3-axis fine gravity tuck ONCE on the winning candidate!
    let (_, _, proto, mut hi_x, valid_y0, off_x, off_y, max_y0, toward_top) = best_cand?;
    let mut lo_x = (hi_x - 24.0).max(0.0);
    for _ in 0..6 {
        let mid_x = 0.5 * (lo_x + hi_x);
        let test = crate::solver::translate_instance(
            &proto,
            set_id,
            Vec2::new(mid_x + off_x, valid_y0 + off_y),
        );
        if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
            hi_x = mid_x;
        } else {
            lo_x = mid_x;
        }
    }

    let mut cur_y = valid_y0;
    let wall_y = if toward_top { max_y0 } else { 0.0 };
    let mut bad_y = wall_y;
    let mut found_bad_y = false;
    let mut y_step = 24.0_f64;
    for _ in 0..8 {
        let try_y = if toward_top {
            (cur_y + y_step).min(max_y0)
        } else {
            (cur_y - y_step).max(0.0)
        };
        if (try_y - cur_y).abs() <= 1e-6 {
            break;
        }
        let test =
            crate::solver::translate_instance(&proto, set_id, Vec2::new(hi_x + off_x, try_y + off_y));
        if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
            cur_y = try_y;
            y_step *= 1.8;
        } else {
            bad_y = try_y;
            found_bad_y = true;
            break;
        }
    }
    if found_bad_y {
        for _ in 0..6 {
            let mid_y = 0.5 * (cur_y + bad_y);
            let test = crate::solver::translate_instance(
                &proto,
                set_id,
                Vec2::new(hi_x + off_x, mid_y + off_y),
            );
            if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
                cur_y = mid_y;
            } else {
                bad_y = mid_y;
            }
        }
    }

    let mut bx2 = hi_x;
    let mut hit2 = false;
    let mut step2 = 22.0_f64;
    for _ in 0..5 {
        let try_x = (hi_x - step2).max(0.0);
        if try_x >= hi_x - 1e-4 {
            break;
        }
        let test = crate::solver::translate_instance(
            &proto,
            set_id,
            Vec2::new(try_x + off_x, cur_y + off_y),
        );
        if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
            hi_x = try_x;
            if hi_x <= 1e-4 {
                break;
            }
            step2 *= 2.0;
        } else {
            bx2 = try_x;
            hit2 = true;
            break;
        }
    }
    if hit2 {
        for _ in 0..5 {
            let mid_x = 0.5 * (bx2 + hi_x);
            let test = crate::solver::translate_instance(
                &proto,
                set_id,
                Vec2::new(mid_x + off_x, cur_y + off_y),
            );
            if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
                hi_x = mid_x;
            } else {
                bx2 = mid_x;
            }
        }
    }

    // Diagonal 2D settle along slanted seams
    if hi_x > 0.5 && !heavy_block {
        let max_x0 = (l - proto.aabb.width() - 2.0 * (margin + 1e-6)).max(0.0);
        for &(dx_u, dy_u) in &[(-1.0, -0.55), (-0.707, -0.707), (-1.0, 0.55), (-0.707, 0.707)] {
            let mut step_d = 14.0_f64;
            for _ in 0..4 {
                let tx = (hi_x + dx_u * step_d).clamp(0.0, max_x0);
                let ty = (cur_y + dy_u * step_d).clamp(0.0, max_y0);
                if tx >= hi_x - 0.12 {
                    step_d *= 0.5;
                    continue;
                }
                let test = crate::solver::translate_instance(
                    &proto,
                    set_id,
                    Vec2::new(tx + off_x, ty + off_y),
                );
                if is_valid_placement(&test, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
                    hi_x = tx;
                    cur_y = ty;
                } else {
                    step_d *= 0.5;
                }
            }
        }
    }

    let final_inst =
        crate::solver::translate_instance(&proto, set_id, Vec2::new(hi_x + off_x, cur_y + off_y));
    if is_valid_placement(&final_inst, placed, grid, cands, prep, margin, STAGE1_SAFE_GAP) {
        Some(final_inst)
    } else {
        None
    }
}

#[inline]
pub(crate) fn is_valid_placement(
    cand: &PlacedInstance,
    placed: &[PlacedInstance],
    grid: &mut SpatialIndex,
    cands: &mut Vec<usize>,
    prep: &PreparedProblem,
    sheet_margin: f64,
    min_gap: f64,
) -> bool {
    if !instance_inside_sheet(cand, prep, sheet_margin) {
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
