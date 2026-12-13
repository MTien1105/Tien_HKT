//! Main two-stage solver orchestrator (`solver/mod.rs`):
//! - Preprocessing & instant `n = 0` feasibility gate
//! - 4-Level Fail-Fast collision engine (AABB -> Poles SoA -> Outer Surrogate <= 24v -> Exact f64)
//! - Stage 1 (0.5-4s): Parallel Periodic Interlocking Strip Tiling + Global Multi-Set Constructive
//! - Stage 2 (up to soft limit 105s): Lock-free multi-threaded Sparrow Portfolio + Conservative Early Stopping

pub mod constructive;
pub mod lattice;
pub mod loss;
pub mod pair;
pub mod sparrow;
pub mod strip_pack;
pub mod tiling;

use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::geom::decompose::{simplify_polygon_vw, triangulate_polygon};
use crate::geom::distance::{
    build_edge_chunks, circle_circle_dist, circle_inside_sheet, polygon_circle_dist,
    polygon_inside_sheet, polygon_polygon_dist, polygon_polygon_dist_chunked_upto, EdgeChunk,
    MAX_EDGE_CHUNKS,
};
use crate::geom::offset::{build_outer_surrogate, strict_upper_bound_n};
use crate::geom::poles::{compute_poles, PolesSoa};
use crate::geom::{clean_collinear, polygon_centroid, Aabb, RigidTransform, Vec2};
use crate::model::{Placement, Problem, RotationPolicy, Shape, Solution};
use crate::solver::pair::{
    compute_candidate_angles, discover_hetero_mate, discover_pair_pocket_mate,
    discover_peer_panel_pair, discover_pocket_mates, discover_self_pairs, PeerPairTemplate,
    PocketMateTemplate, SelfPairTemplate,
};
use crate::verifier::verify_solution;

pub const STAGE1_SAFE_GAP: f64 = 1.001;
pub const STAGE2_SAFE_GAP: f64 = 1.0005;
pub const STAGE2_SHEET_MARGIN: f64 = 1e-4;

#[derive(Clone, Debug)]
pub struct SolveConfig {
    pub time_limit_secs: f64,
    pub seed: u64,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            time_limit_secs: crate::DEFAULT_TIME_LIMIT_SECS,
            seed: 2026_1211,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolveOutcome {
    pub solution: Solution,
    pub n: usize,
    pub n_stage1: usize,
    pub n_max_strict: usize,
    pub waste_area: f64,
    pub utilization: f64,
    pub elapsed_secs: f64,
}

pub struct PreparedPiece {
    pub spec_idx: usize,
    pub area: f64,
    pub pivot: Vec2,
    pub bounding_radius: f64,
    pub clean_poly: Vec<Vec2>,
    pub triangles: Vec<[Vec2; 3]>,
    pub tri_aabbs: Vec<Aabb>,
    pub coarse_triangles: Vec<[Vec2; 3]>,
    pub coarse_tri_aabbs: Vec<Aabb>,
    pub outer_surrogate: Option<Vec<Vec2>>,
    pub poles: PolesSoa,
    pub candidate_angles: Vec<f64>,
    pub self_pair: Option<SelfPairTemplate>,
    pub pocket_mate: Option<PocketMateTemplate>,
    /// Multi-cavity pocket slots on the same host (e.g. 2+ circles in a star's valleys).
    /// When non-empty, `pocket_slots[0]` matches `pocket_mate`.
    pub pocket_slots: Vec<PocketMateTemplate>,
}

pub struct PreparedProblem {
    pub problem: Problem,
    pub pieces: Vec<PreparedPiece>,
    pub pieces_per_set: usize,
    pub n_max_strict: usize,
    pub has_coarse_polys: bool,
    pub peer_pairs: Vec<PeerPairTemplate>,
}

impl PreparedProblem {
    pub fn new(problem: Problem) -> Self {
        Self::new_with_deadline(problem, Instant::now() + Duration::from_secs(2))
    }

    pub fn new_with_deadline(problem: Problem, prep_deadline: Instant) -> Self {
        let n_max_strict = strict_upper_bound_n(&problem);
        let pieces_per_set = problem.pieces_per_set();
        let sheet_l = problem.length;
        let sheet_w = problem.width;
        let continuous_rot = matches!(problem.constraints.rotation, RotationPolicy::Continuous);

        let pieces = problem
            .pieces
            .par_iter()
            .enumerate()
            .map(|(spec_idx, spec)| {
                let area = spec.shape.area();
                let candidate_angles = match &problem.constraints.rotation {
                    RotationPolicy::AllowedAnglesRad(angs) if !angs.is_empty() => angs.clone(),
                    _ => compute_candidate_angles(&spec.shape, sheet_l, sheet_w, 16),
                };
                let poles = compute_poles(&spec.shape, 8);

                match &spec.shape {
                    Shape::Circle { radius } => PreparedPiece {
                        spec_idx,
                        area,
                        pivot: Vec2::ZERO,
                        bounding_radius: *radius,
                        clean_poly: Vec::new(),
                        triangles: Vec::new(),
                        tri_aabbs: Vec::new(),
                        coarse_triangles: Vec::new(),
                        coarse_tri_aabbs: Vec::new(),
                        outer_surrogate: None,
                        poles,
                        candidate_angles,
                        self_pair: None,
                        pocket_mate: None,
                        pocket_slots: Vec::new(),
                    },
                    Shape::Polygon { vertices } => {
                        let clean_poly = clean_collinear(vertices, 1e-8);
                        let pivot = polygon_centroid(&clean_poly);
                        let bounding_radius = clean_poly
                            .iter()
                            .map(|v| v.dist(pivot))
                            .fold(1.0_f64, f64::max);
                        let triangles = triangulate_polygon(&clean_poly);
                        let tri_aabbs: Vec<Aabb> = triangles
                            .iter()
                            .map(|t| Aabb {
                                min_x: t[0].x.min(t[1].x).min(t[2].x),
                                min_y: t[0].y.min(t[1].y).min(t[2].y),
                                max_x: t[0].x.max(t[1].x).max(t[2].x),
                                max_y: t[0].y.max(t[1].y).max(t[2].y),
                            })
                            .collect();
                        let (coarse_triangles, coarse_tri_aabbs) = if clean_poly.len() > 28 {
                            let cpoly = simplify_polygon_vw(&clean_poly, 16);
                            let ctris = triangulate_polygon(&cpoly);
                            let caabbs: Vec<Aabb> = ctris
                                .iter()
                                .map(|t| Aabb {
                                    min_x: t[0].x.min(t[1].x).min(t[2].x),
                                    min_y: t[0].y.min(t[1].y).min(t[2].y),
                                    max_x: t[0].x.max(t[1].x).max(t[2].x),
                                    max_y: t[0].y.max(t[1].y).max(t[2].y),
                                })
                                .collect();
                            (ctris, caabbs)
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        let outer_surrogate = if clean_poly.len() > 28 {
                            Some(build_outer_surrogate(&clean_poly, 0.5005, 24))
                        } else {
                            None
                        };
                        let self_pair = if spec.quantity >= 2 || n_max_strict >= 2 {
                            discover_self_pairs(
                                spec_idx,
                                &clean_poly,
                                area,
                                pivot,
                                &candidate_angles,
                                continuous_rot,
                                STAGE1_SAFE_GAP,
                                prep_deadline,
                            )
                        } else {
                            None
                        };
                        PreparedPiece {
                            spec_idx,
                            area,
                            pivot,
                            bounding_radius,
                            clean_poly,
                            triangles,
                            tri_aabbs,
                            coarse_triangles,
                            coarse_tri_aabbs,
                            outer_surrogate,
                            poles,
                            candidate_angles,
                            self_pair,
                            pocket_mate: None,
                            pocket_slots: Vec::new(),
                        }
                    }
                }
            })
            .collect::<Vec<_>>();

        // Discover asymmetric pocket mates (`Conv(Host) \ Host`) for pieces fitting inside concave cavities,
        // supporting multi-cavity hosts (stars/combs/U-frames), solid inserts larger than thin frames
        // (e.g. solid rect inside U-frame), and acyclic multi-level Russian-doll nesting (`CORE -> C_MID -> C_OUTER`).
        let mut pieces = pieces;
        let mut host_slots: Vec<usize> = problem
            .pieces
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if !pieces[i].clean_poly.is_empty() {
                    let hull = crate::geom::offset::convex_hull(&pieces[i].clean_poly);
                    let ha = crate::geom::polygon_area(&hull);
                    let solidity = if ha > 1e-6 { pieces[i].area / ha } else { 1.0 };
                    if solidity < 0.72 {
                        p.quantity * 4
                    } else if pieces[i].area >= 18_000.0 {
                        p.quantity * 2
                    } else {
                        p.quantity
                    }
                } else {
                    p.quantity
                }
            })
            .collect();
        let mut host_claimed: Vec<Vec<(f64, Vec2, f64)>> = vec![Vec::new(); pieces.len()];
        let mut guest_order: Vec<usize> = (0..pieces.len()).collect();
        guest_order.sort_by(|&a, &b| pieces[b].area.partial_cmp(&pieces[a].area).unwrap());
        let creates_cycle = |h_idx: usize, g_idx: usize, pcs: &[PreparedPiece]| -> bool {
            let mut cur = h_idx;
            for _ in 0..pcs.len() {
                if cur == g_idx {
                    return true;
                }
                if let Some(pm) = &pcs[cur].pocket_mate {
                    cur = pm.host_spec;
                } else {
                    return false;
                }
            }
            true
        };
        for &g_idx in &guest_order {
            if Instant::now() >= prep_deadline {
                break;
            }
            let g_rad = pieces[g_idx].bounding_radius;
            let mut best_pms: (f64, Vec<PocketMateTemplate>) = (0.0, Vec::new());
            for h_idx in 0..pieces.len() {
                if h_idx == g_idx
                    || host_slots[h_idx] == 0
                    || pieces[h_idx].clean_poly.is_empty()
                    || creates_cycle(h_idx, g_idx, &pieces)
                {
                    continue;
                }
                let h_qty = problem.pieces[h_idx].quantity.max(1);
                let g_qty = problem.pieces[g_idx].quantity.max(1);
                let want_slots = g_qty.div_ceil(h_qty).clamp(1, 4);
                let mut cand_slots = discover_pocket_mates(
                    h_idx,
                    &pieces[h_idx].clean_poly,
                    pieces[h_idx].area,
                    pieces[h_idx].pivot,
                    &pieces[h_idx].candidate_angles,
                    g_idx,
                    &problem.pieces[g_idx].shape,
                    &pieces[g_idx].clean_poly,
                    pieces[g_idx].area,
                    pieces[g_idx].pivot,
                    &pieces[g_idx].candidate_angles,
                    want_slots,
                    STAGE1_SAFE_GAP,
                    prep_deadline,
                );
                if cand_slots.is_empty() {
                    if let Some(sp) = pieces[h_idx].self_pair.as_ref() {
                        if host_slots[h_idx] >= 2 || n_max_strict >= 2 {
                            if let Some(pm) = discover_pair_pocket_mate(
                                h_idx,
                                &pieces[h_idx].clean_poly,
                                pieces[h_idx].pivot,
                                sp,
                                g_idx,
                                &problem.pieces[g_idx].shape,
                                &pieces[g_idx].clean_poly,
                                pieces[g_idx].area,
                                pieces[g_idx].pivot,
                                &pieces[g_idx].candidate_angles,
                                STAGE1_SAFE_GAP,
                                prep_deadline,
                            ) {
                                cand_slots.push(pm);
                            }
                        }
                    }
                }
                // Filter out any slot clashing with already-claimed guests on this host
                cand_slots.retain(|pm| {
                    !host_claimed[h_idx].iter().any(|&(cth, coff, crad)| {
                        let dth = (cth - pm.host_theta).abs().rem_euclid(std::f64::consts::TAU);
                        let same_th = dth < 0.03 || (std::f64::consts::TAU - dth) < 0.03;
                        same_th && coff.dist(pm.rel_offset) < (crad + g_rad) * 0.72 + STAGE1_SAFE_GAP
                    })
                });
                if !cand_slots.is_empty() {
                    let total_saved: f64 = cand_slots.iter().map(|pm| pm.saved_area).sum();
                    // Best-fit weighting when many heterogeneous qty=1 pieces compete for cavities:
                    // prefer tighter host cavities so small pieces don't steal giant cavities from large pieces.
                    let score = if g_qty == 1 && h_qty == 1 && pieces.len() >= 6 {
                        let h_hull = crate::geom::offset::convex_hull(&pieces[h_idx].clean_poly);
                        let h_hull_area =
                            crate::geom::polygon_signed_area(&h_hull).abs().max(pieces[h_idx].area);
                        let pocket_budget = (h_hull_area - pieces[h_idx].area).max(pieces[g_idx].area);
                        let tightness = (pieces[g_idx].area / pocket_budget).clamp(0.25, 1.0);
                        total_saved * (0.35 + 0.65 * tightness)
                    } else {
                        total_saved
                    };
                    if score > best_pms.0 {
                        best_pms = (score, cand_slots);
                    }
                }
            }
            if !best_pms.1.is_empty() {
                let slots = best_pms.1;
                let h_spec = slots[0].host_spec;
                let consume = problem.pieces[g_idx].quantity.min(host_slots[h_spec]);
                host_slots[h_spec] = host_slots[h_spec].saturating_sub(consume);
                for pm in &slots {
                    host_claimed[h_spec].push((pm.host_theta, pm.rel_offset, g_rad));
                }
                pieces[g_idx].pocket_mate = Some(slots[0].clone());
                pieces[g_idx].pocket_slots = slots;
            }
        }

        // 2. Discover heterogeneous complementary pairs (e.g. left/right trouser panels with quantity == 1)
        // for any polygon without a pocket_mate or strong self_pair, respecting descending-area placement order.
        let mut guest_used = vec![false; pieces.len()];
        for (idx, p) in pieces.iter().enumerate() {
            if let Some(pm) = &p.pocket_mate {
                guest_used[idx] = true;
                guest_used[pm.host_spec] = true;
            }
        }
        for rank_pos in 1..guest_order.len() {
            if Instant::now() >= prep_deadline {
                break;
            }
            let g_idx = guest_order[rank_pos];
            if guest_used[g_idx]
                || pieces[g_idx].clean_poly.is_empty()
                || pieces[g_idx]
                    .self_pair
                    .as_ref()
                    .is_some_and(|sp| sp.efficiency_gain > 0.11 && problem.pieces[g_idx].quantity >= 2)
            {
                continue;
            }
            let mut best_hm: Option<PocketMateTemplate> = None;
            for &h_idx in &guest_order[..rank_pos] {
                if h_idx == g_idx || host_slots[h_idx] == 0 || pieces[h_idx].clean_poly.is_empty() {
                    continue;
                }
                // If host already forms a near-rectangular >85%-fill 180-deg self-pair, don't disrupt its grid rows with a hetero mate
                if pieces[h_idx].self_pair.as_ref().is_some_and(|sp| {
                    let comb_a = (sp.combined_aabb.width() * sp.combined_aabb.height()).max(1e-6);
                    (2.0 * pieces[h_idx].area) / comb_a > 0.85
                }) {
                    continue;
                }
                if let Some(hm) = discover_hetero_mate(
                    h_idx,
                    &pieces[h_idx].clean_poly,
                    pieces[h_idx].area,
                    pieces[h_idx].pivot,
                    &pieces[h_idx].candidate_angles,
                    g_idx,
                    &pieces[g_idx].clean_poly,
                    pieces[g_idx].area,
                    pieces[g_idx].pivot,
                    &pieces[g_idx].candidate_angles,
                    sheet_w,
                    STAGE1_SAFE_GAP,
                    prep_deadline,
                ) {
                    if best_hm.as_ref().is_none_or(|b| hm.saved_area > b.saved_area) {
                        best_hm = Some(hm);
                    }
                }
            }
            if let Some(hm) = best_hm {
                let consume = problem.pieces[g_idx].quantity.min(host_slots[hm.host_spec]);
                host_slots[hm.host_spec] = host_slots[hm.host_spec].saturating_sub(consume);
                guest_used[g_idx] = true;
                pieces[g_idx].pocket_slots = vec![hm.clone()];
                pieces[g_idx].pocket_mate = Some(hm);
            }
        }

        // 3. Discover chiral left/right & complementary peer-panel pairs `(spec_a, spec_b)` in parallel.
        let set_area = problem.set_area().max(1.0);
        let peer_cands: Vec<usize> = guest_order
            .iter()
            .copied()
            .filter(|&s| {
                !pieces[s].clean_poly.is_empty()
                    && problem.pieces[s].quantity > 0
                    && pieces[s].area >= (set_area * 0.012).min(4500.0)
            })
            .take(14)
            .collect();
        let mut pair_jobs: Vec<(usize, usize)> = Vec::new();
        for i in 0..peer_cands.len() {
            for j in (i + 1)..peer_cands.len() {
                let sa = peer_cands[i];
                let sb = peer_cands[j];
                let ratio = pieces[sb].area / pieces[sa].area.max(1.0);
                if (0.40..=2.50).contains(&ratio) {
                    pair_jobs.push((sa, sb));
                }
            }
        }
        let peer_deadline = prep_deadline.max(Instant::now() + Duration::from_millis(65));
        let mut peer_pairs: Vec<PeerPairTemplate> = pair_jobs
            .par_iter()
            .filter_map(|&(sa, sb)| {
                discover_peer_panel_pair(
                    sa,
                    &pieces[sa].clean_poly,
                    pieces[sa].area,
                    pieces[sa].pivot,
                    &pieces[sa].candidate_angles,
                    sb,
                    &pieces[sb].clean_poly,
                    pieces[sb].area,
                    pieces[sb].pivot,
                    &pieces[sb].candidate_angles,
                    sheet_w,
                    continuous_rot,
                    STAGE1_SAFE_GAP,
                    peer_deadline,
                )
            })
            .collect();
        peer_pairs.sort_by(|a, b| {
            let wa = (a.combined_fill + 0.45 * a.fill_gain)
                * (pieces[a.spec_a].area + pieces[a.spec_b].area);
            let wb = (b.combined_fill + 0.45 * b.fill_gain)
                * (pieces[b.spec_a].area + pieces[b.spec_b].area);
            wb.total_cmp(&wa)
        });

        let has_coarse_polys = pieces.iter().any(|p| !p.coarse_triangles.is_empty());
        Self {
            problem,
            pieces,
            pieces_per_set,
            n_max_strict,
            has_coarse_polys,
            peer_pairs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlacedInstance {
    pub spec_idx: usize,
    pub set_id: usize,
    pub tf: RigidTransform,
    pub aabb: Aabb,
    pub world_center: Vec2,
    pub world_poles: PolesSoa,
    pub world_outer: Vec<Vec2>,
    pub world_poly: Vec<Vec2>,
    pub edge_chunks: [EdgeChunk; MAX_EDGE_CHUNKS],
    pub num_chunks: u8,
}

pub fn build_instance(
    prep: &PreparedProblem,
    spec_idx: usize,
    set_id: usize,
    tf: RigidTransform,
) -> PlacedInstance {
    let pp = &prep.pieces[spec_idx];
    let mut inst = PlacedInstance {
        spec_idx,
        set_id,
        tf,
        aabb: Aabb::EMPTY,
        world_center: Vec2::ZERO,
        world_poles: PolesSoa::default(),
        world_outer: Vec::with_capacity(pp.outer_surrogate.as_ref().map_or(0, |o| o.len())),
        world_poly: Vec::with_capacity(pp.clean_poly.len()),
        edge_chunks: [EdgeChunk::default(); MAX_EDGE_CHUNKS],
        num_chunks: 0,
    };
    update_instance_in_place(&mut inst, prep, spec_idx, set_id, tf);
    inst
}

/// Zero-allocation in-place geometry transform update for hot inner loops.
/// Triangles are no longer transformed here (computed lazily only when `d == 0.0`).
#[inline]
pub fn update_instance_in_place(
    inst: &mut PlacedInstance,
    prep: &PreparedProblem,
    spec_idx: usize,
    set_id: usize,
    tf: RigidTransform,
) {
    let pp = &prep.pieces[spec_idx];
    inst.spec_idx = spec_idx;
    inst.set_id = set_id;
    inst.tf = tf;
    pp.poles.transform_into(tf, &mut inst.world_poles);

    match &prep.problem.pieces[spec_idx].shape {
        Shape::Circle { radius } => {
            let c = tf.apply(Vec2::ZERO);
            inst.world_center = c;
            inst.aabb = Aabb::from_circle(c, *radius);
            inst.world_outer.clear();
            inst.world_poly.clear();
            inst.num_chunks = 0;
        }
        Shape::Polygon { .. } => {
            inst.world_center = tf.apply(pp.pivot);
            tf.apply_into(&pp.clean_poly, &mut inst.world_poly);
            inst.aabb = Aabb::from_points(&inst.world_poly);
            inst.num_chunks = build_edge_chunks(&inst.world_poly, &mut inst.edge_chunks) as u8;
            if let Some(outer) = &pp.outer_surrogate {
                tf.apply_into(outer, &mut inst.world_outer);
            } else {
                inst.world_outer.clear();
            }
        }
    }
}

/// Fast pure-translation clone from a zero-centered prototype (skips trigonometry).
pub fn translate_instance(proto: &PlacedInstance, set_id: usize, delta: Vec2) -> PlacedInstance {
    let mut out = proto.clone();
    out.set_id = set_id;
    out.tf.tx += delta.x;
    out.tf.ty += delta.y;
    out.aabb.min_x += delta.x;
    out.aabb.max_x += delta.x;
    out.aabb.min_y += delta.y;
    out.aabb.max_y += delta.y;
    out.world_center = out.world_center + delta;
    for x in &mut out.world_poles.xs {
        *x += delta.x;
    }
    for y in &mut out.world_poles.ys {
        *y += delta.y;
    }
    for v in &mut out.world_outer {
        *v = *v + delta;
    }
    for v in &mut out.world_poly {
        *v = *v + delta;
    }
    for c in &mut out.edge_chunks[..(out.num_chunks as usize)] {
        c.aabb.min_x += delta.x;
        c.aabb.max_x += delta.x;
        c.aabb.min_y += delta.y;
        c.aabb.max_y += delta.y;
    }
    out
}

#[inline]
pub fn instance_inside_sheet(inst: &PlacedInstance, prep: &PreparedProblem, margin: f64) -> bool {
    let l = prep.problem.length;
    let w = prep.problem.width;
    let ok_box = match &prep.problem.pieces[inst.spec_idx].shape {
        Shape::Polygon { .. } => {
            inst.aabb.min_x >= margin
                && inst.aabb.min_y >= margin
                && inst.aabb.max_x <= l - margin
                && inst.aabb.max_y <= w - margin
                && polygon_inside_sheet(&inst.world_poly, l, w, -margin)
        }
        Shape::Circle { radius } => circle_inside_sheet(inst.world_center, *radius, l, w, -margin),
    };
    if !ok_box {
        return false;
    }
    for dz in &prep.problem.constraints.defect_zones {
        let d = match &prep.problem.pieces[inst.spec_idx].shape {
            Shape::Polygon { .. } => polygon_polygon_dist(&inst.world_poly, dz),
            Shape::Circle { radius } => polygon_circle_dist(dz, inst.world_center, *radius),
        };
        if d < STAGE1_SAFE_GAP {
            return false;
        }
    }
    true
}

/// Level-3 Outer Surrogate fast safe-accept check (each outer surrogate encloses its polygon + 0.5005 mm).
#[inline]
pub fn outer_surrogates_disjoint(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
) -> bool {
    if a.world_outer.is_empty() && b.world_outer.is_empty() {
        return false;
    }
    match (
        &prep.problem.pieces[a.spec_idx].shape,
        &prep.problem.pieces[b.spec_idx].shape,
    ) {
        (Shape::Polygon { .. }, Shape::Polygon { .. }) => {
            let pa = if !a.world_outer.is_empty() {
                &a.world_outer
            } else {
                &a.world_poly
            };
            let pb = if !b.world_outer.is_empty() {
                &b.world_outer
            } else {
                &b.world_poly
            };
            let need = if !a.world_outer.is_empty() && !b.world_outer.is_empty() {
                0.0
            } else {
                0.5005
            };
            polygon_polygon_dist(pa, pb) > need
        }
        (Shape::Polygon { .. }, Shape::Circle { radius }) => {
            !a.world_outer.is_empty()
                && polygon_circle_dist(&a.world_outer, b.world_center, radius + 0.5005) > 0.0
        }
        (Shape::Circle { radius }, Shape::Polygon { .. }) => {
            !b.world_outer.is_empty()
                && polygon_circle_dist(&b.world_outer, a.world_center, radius + 0.5005) > 0.0
        }
        _ => false,
    }
}

#[inline]
pub fn exact_instances_dist(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
) -> f64 {
    exact_instances_dist_upto(a, b, prep, f64::INFINITY)
}

/// Exact distance when it is `< cutoff`, otherwise some value `>= cutoff` (cheaper in dense layouts).
#[inline]
pub fn exact_instances_dist_upto(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
    cutoff: f64,
) -> f64 {
    match (
        &prep.problem.pieces[a.spec_idx].shape,
        &prep.problem.pieces[b.spec_idx].shape,
    ) {
        (Shape::Polygon { .. }, Shape::Polygon { .. }) => polygon_polygon_dist_chunked_upto(
            &a.world_poly,
            &a.edge_chunks[..(a.num_chunks as usize)],
            &b.world_poly,
            &b.edge_chunks[..(b.num_chunks as usize)],
            cutoff,
        ),
        (Shape::Polygon { .. }, Shape::Circle { radius }) => {
            polygon_circle_dist(&a.world_poly, b.world_center, *radius)
        }
        (Shape::Circle { radius }, Shape::Polygon { .. }) => {
            polygon_circle_dist(&b.world_poly, a.world_center, *radius)
        }
        (Shape::Circle { radius: r1 }, Shape::Circle { radius: r2 }) => {
            circle_circle_dist(a.world_center, *r1, b.world_center, *r2)
        }
    }
}

/// Computes a tight forward `+x` step when `cand` violates `min_gap` against `obs`,
/// using Y-overlapping `EdgeChunk` pairs instead of full `obs.aabb.max_x - cand.aabb.min_x`
/// so L-shapes, curved waistbands, and tapered legs never jump over deep concave pockets.
#[inline]
pub fn chunk_pair_clear_dx(cand: &PlacedInstance, obs: &PlacedInstance, min_gap: f64) -> f64 {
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
                if cc.aabb.min_x <= co.aabb.max_x + min_gap
                    && cc.aabb.max_x + min_gap >= co.aabb.min_x
                {
                    let dx = co.aabb.max_x - cc.aabb.min_x + min_gap;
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
    (obs.aabb.max_x - cand.aabb.min_x + min_gap).max(0.25)
}

/// 4-Level Fail-Fast boolean collision test:
/// 1. AABB -> 2. Medial-Axis Poles SoA -> 3. Outer Surrogate <= 24v -> 4. Exact f64 vector distance.
#[inline]
pub fn instances_violate_gap(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
    min_gap: f64,
) -> bool {
    if !a.aabb.expanded(min_gap).intersects(b.aabb) {
        return false;
    }
    if a.world_poles.violates_gap(&b.world_poles, min_gap) {
        return true;
    }
    exact_instances_dist_upto(a, b, prep, min_gap) < min_gap
}

/// Converts internal `PlacedInstance` list into an exact 10-decimal rounded `Solution`
/// preserving original input vertex counts & ordering, renumbering `set_id` consecutively `1..=n`.
pub fn instances_to_solution(prep: &PreparedProblem, instances: &[PlacedInstance]) -> Solution {
    if instances.is_empty() {
        return Solution::empty();
    }
    let mut set_ids: Vec<usize> = instances.iter().map(|i| i.set_id).collect();
    set_ids.sort_unstable();
    set_ids.dedup();

    let mut placements = Vec::with_capacity(instances.len());
    for inst in instances {
        let canonical_set = set_ids.binary_search(&inst.set_id).unwrap_or(0) + 1;
        let spec = &prep.problem.pieces[inst.spec_idx];
        placements.push(Placement::from_transform_rounded(
            canonical_set,
            spec,
            inst.tf,
        ));
    }
    Solution { placements }
}

#[inline]
pub(crate) fn layout_used_max_x(instances: &[PlacedInstance]) -> f64 {
    instances.iter().map(|i| i.aabb.max_x).fold(0.0_f64, f64::max)
}

/// Full end-to-end two-stage solver with mandatory Exact Vector Verifier gate before returning.
pub fn solve_problem(problem: &Problem, cfg: &SolveConfig) -> SolveOutcome {
    let start = Instant::now();
    // Guard the official 120s hard exam cutoff (< 110s soft cap) so final verification + JSON output never overrun 120s
    let safe_secs = if cfg.time_limit_secs > 109.0 && cfg.time_limit_secs <= 120.5 {
        109.0
    } else {
        cfg.time_limit_secs.max(0.2)
    };
    let soft_budget = Duration::from_secs_f64(safe_secs);
    let deadline = start + soft_budget;
    let num_threads = rayon::current_num_threads().max(1);
    let thread_scale = (8.0 / (num_threads as f64)).clamp(0.65, 2.20);
    let prep_cap = Duration::from_secs_f64((safe_secs * 0.10 * thread_scale).clamp(0.14, 2.60));
    let prep = PreparedProblem::new_with_deadline(problem.clone(), (start + prep_cap).min(deadline));
    if prep.n_max_strict == 0 {
        let rep = verify_solution(problem, &Solution::empty());
        return SolveOutcome {
            solution: Solution::empty(),
            n: 0,
            n_stage1: 0,
            n_max_strict: 0,
            waste_area: rep.waste_area,
            utilization: 0.0,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
    }

    let mut best_sol = Solution::empty();
    let mut best_insts: Vec<PlacedInstance> = Vec::new();
    let mut best_n = 0usize;
    let mut best_used_max_x = f64::INFINITY;

    let consider_stage1_cand = |cand: Vec<PlacedInstance>,
                                best_n: &mut usize,
                                best_used_max_x: &mut f64,
                                best_sol: &mut Solution,
                                best_insts: &mut Vec<PlacedInstance>| {
        if cand.is_empty() {
            return;
        }
        let n_cand = cand.len() / prep.pieces_per_set;
        let cand_max_x = layout_used_max_x(&cand);
        if n_cand > *best_n || (n_cand == *best_n && cand_max_x + 1e-3 < *best_used_max_x) {
            let sol = instances_to_solution(&prep, &cand);
            let rep = verify_solution(problem, &sol);
            if !rep.valid && std::env::var_os("FABRIC_NEST_TRACE").is_some() {
                eprintln!(
                    "[trace] stage1 REJECTED n={} err={:?}",
                    n_cand,
                    rep.errors.first()
                );
            }
            if rep.valid
                && (rep.n > *best_n || (rep.n == *best_n && cand_max_x + 1e-3 < *best_used_max_x))
            {
                *best_n = rep.n;
                *best_used_max_x = cand_max_x;
                *best_sol = sol;
                *best_insts = cand;
            } else if !rep.valid {
                // Repair instead of Reject: try short local Sparrow repair (350 ms) on near-valid Stage 1 layouts
                if let Some((rep_insts, rep_sol)) = sparrow::repair_near_valid_layout(
                    &prep,
                    &cand,
                    n_cand,
                    Duration::from_millis(350),
                    deadline,
                ) {
                    let rep_max_x = layout_used_max_x(&rep_insts);
                    if n_cand > *best_n
                        || (n_cand == *best_n && rep_max_x + 1e-3 < *best_used_max_x)
                    {
                        if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
                            eprintln!(
                                "[trace] stage1 REPAIRED n={} used_max_x={:.1}",
                                n_cand, rep_max_x
                            );
                        }
                        *best_n = n_cand;
                        *best_used_max_x = rep_max_x;
                        *best_sol = rep_sol;
                        *best_insts = rep_insts;
                    }
                }
            }
        }
    };

    // --- STAGE 1C: Dedicated Uncontested Lattice Cell Synthesis + Multi-Band V7 Nesting ---
    // Running 1C with full Rayon threads before 1A prevents 4-vCPU starvation where 1C timed out mid-angle-sweep.
    let now_s1c = Instant::now();
    let (cell_cap, lat_pack_cap) = if safe_secs <= 3.5 {
        (
            Duration::from_secs_f64((safe_secs * 0.10 * thread_scale).clamp(0.18, 0.55)),
            Duration::from_secs_f64((safe_secs * 0.14 * thread_scale).clamp(0.22, 0.70)),
        )
    } else {
        (
            Duration::from_secs_f64((safe_secs * 0.13 * thread_scale).clamp(0.45, 5.50)),
            Duration::from_secs_f64((safe_secs * 0.17 * thread_scale).clamp(0.50, 6.80)),
        )
    };
    let lattice_cells =
        lattice::compute_all_lattice_cells(&prep, (now_s1c + cell_cap).min(deadline));
    let now_lat_pack = Instant::now();
    let lattice_cand = lattice::solve_from_cells(
        &prep,
        &lattice_cells,
        (now_lat_pack + lat_pack_cap).min(deadline),
    );
    if std::env::var_os("FABRIC_NEST_TRACE").is_some() && !lattice_cand.is_empty() {
        eprintln!(
            "[trace] stage1c lattice n={} used_max_x={:.1}",
            lattice_cand.len() / prep.pieces_per_set.max(1),
            layout_used_max_x(&lattice_cand)
        );
    }
    consider_stage1_cand(
        lattice_cand,
        &mut best_n,
        &mut best_used_max_x,
        &mut best_sol,
        &mut best_insts,
    );

    // --- STAGE 1E: Continuous Exact-Contour Skyline + Bidirectional Jostle Metaheuristic (from V9) ---
    // Targeted at low-n high-type / low-util sets so it never slows down already-dense lattice solutions.
    let cur_util_after_1c = ((best_n as f64) * problem.set_area()) / problem.sheet_area().max(1.0);
    let now_s1e = Instant::now();
    if best_n < prep.n_max_strict
        && ((best_n <= 12 && problem.pieces.len() >= 10) || cur_util_after_1c < 0.78)
        && now_s1e + Duration::from_millis(160) < deadline
    {
        let jostle_frac = if best_n <= 10 && problem.pieces.len() >= 10 {
            0.22
        } else if cur_util_after_1c < 0.76 {
            0.16
        } else {
            0.10
        };
        let jostle_cap =
            Duration::from_secs_f64((safe_secs * jostle_frac * thread_scale).clamp(0.30, 4.50));
        if let Some(jostle_cand) = strip_pack::solve_jostle_metaheuristic(
            &prep,
            &lattice_cells,
            best_n,
            cfg.seed,
            (now_s1e + jostle_cap).min(deadline),
        ) {
            if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
                eprintln!(
                    "[trace] stage1e jostle n={} used_max_x={:.1}",
                    jostle_cand.len() / prep.pieces_per_set.max(1),
                    layout_used_max_x(&jostle_cand)
                );
            }
            consider_stage1_cand(
                jostle_cand,
                &mut best_n,
                &mut best_used_max_x,
                &mut best_sol,
                &mut best_insts,
            );
        }
    }

    // --- STAGE 1A: Parallel Periodic Strip Tiling (run when 1C hasn't already locked high utilization) ---
    let cur_util = ((best_n as f64) * problem.set_area()) / problem.sheet_area().max(1.0);
    let now_s1a = Instant::now();
    if best_n < prep.n_max_strict
        && (best_n < 3 || cur_util < 0.865)
        && now_s1a + Duration::from_millis(100) < deadline
    {
        let s1a_cap = if best_n >= 3 && cur_util >= 0.65 {
            Duration::from_secs_f64((safe_secs * 0.035 * thread_scale).clamp(0.18, 0.60))
        } else {
            Duration::from_secs_f64((safe_secs * 0.09 * thread_scale).clamp(0.20, 2.80))
        };
        let tiling_deadline = (now_s1a + s1a_cap).min(deadline);
        let tiling_candidates: Vec<Vec<PlacedInstance>> = [0usize, 1, 2, 3]
            .par_iter()
            .map(|&stride| tiling::solve_periodic_tiling(&prep, stride, tiling_deadline))
            .collect();
        for cand in tiling_candidates {
            consider_stage1_cand(
                cand,
                &mut best_n,
                &mut best_used_max_x,
                &mut best_sol,
                &mut best_insts,
            );
        }
    }

    // --- STAGE 1B: Parallel Global Multi-Set Constructive Packing ---
    let now_after_tiling = Instant::now();
    if best_n < prep.n_max_strict && now_after_tiling + Duration::from_millis(120) < deadline {
        let cur_util_1b = ((best_n as f64) * problem.set_area()) / problem.sheet_area().max(1.0);
        let s1b_cap = if best_n >= 3 && cur_util_1b >= 0.65 && safe_secs >= 8.0 {
            Duration::from_secs_f64((safe_secs * 0.045).clamp(0.25, 0.85))
        } else if best_n >= 3 && safe_secs >= 8.0 {
            Duration::from_secs_f64((safe_secs * 0.18).clamp(0.85, 2.6))
        } else {
            Duration::from_secs_f64((safe_secs * 0.24).clamp(0.35, 2.4))
        };
        let s1_deadline = (now_after_tiling + s1b_cap).min(deadline);
        let s1b_floor = best_n.saturating_sub(1);
        let probe_floor = if best_n > 0
            && (best_n * prep.pieces_per_set <= 650 && best_used_max_x > problem.length * 0.88
                || best_used_max_x > problem.length * 0.95)
        {
            s1b_floor
        } else {
            best_n
        };
        if let Some(glob_insts) =
            constructive::solve_global_constructive(&prep, probe_floor, s1_deadline)
        {
            let glob_max_x = layout_used_max_x(&glob_insts);
            let n_glob = glob_insts.len() / prep.pieces_per_set;
            if n_glob > best_n || (n_glob == best_n && glob_max_x + 1e-3 < best_used_max_x) {
                let sol = instances_to_solution(&prep, &glob_insts);
                let rep = verify_solution(problem, &sol);
                if rep.valid
                    && (rep.n > best_n || (rep.n == best_n && glob_max_x + 1e-3 < best_used_max_x))
                {
                    best_n = rep.n;
                    best_used_max_x = glob_max_x;
                    best_sol = sol;
                    best_insts = glob_insts;
                }
            }
        }
    }

    // --- STAGE 1D: Exact Mixed-Set Tail-Box & Large-Cavity Appender (from V9) ---
    let now_tail = Instant::now();
    if best_n > 0 && best_n < prep.n_max_strict && now_tail + Duration::from_millis(120) < deadline {
        let tail_cap = Duration::from_secs_f64((safe_secs * 0.05).clamp(0.20, 1.40));
        if let Some(appended) = constructive::try_append_sets_into_tail_and_cavities(
            &prep,
            &lattice_cells,
            &best_insts,
            (now_tail + tail_cap).min(deadline),
        ) {
            consider_stage1_cand(
                appended,
                &mut best_n,
                &mut best_used_max_x,
                &mut best_sol,
                &mut best_insts,
            );
        }
    }

    let n_stage1 = best_n;
    if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
        eprintln!(
            "[trace] stage1 n={} (n_max_strict={}, used_max_x={:.1}) at {:.2}s",
            n_stage1,
            prep.n_max_strict,
            if best_used_max_x.is_finite() { best_used_max_x } else { 0.0 },
            start.elapsed().as_secs_f64()
        );
    }

    // --- STAGE 2: Multi-threaded Sparrow Overlap Minimization + Strip-Shrink + Periodic Block + LatticeSeed ---
    if best_n < prep.n_max_strict && Instant::now() + Duration::from_millis(80) < deadline {
        let (s2_sol, _s2_n) = sparrow::run_stage2_portfolio(
            &prep,
            &lattice_cells,
            best_insts,
            best_sol,
            best_n,
            cfg.seed,
            deadline,
        );
        best_sol = s2_sol;
    }

    // Final independent safety audit
    let final_rep = verify_solution(problem, &best_sol);
    let (safe_sol, safe_n, wa, util) = if final_rep.valid {
        (
            best_sol,
            final_rep.n,
            final_rep.waste_area,
            final_rep.utilization,
        )
    } else {
        (Solution::empty(), 0, problem.sheet_area(), 0.0)
    };

    SolveOutcome {
        solution: safe_sol,
        n: safe_n,
        n_stage1,
        n_max_strict: prep.n_max_strict,
        waste_area: wa,
        utilization: util,
        elapsed_secs: start.elapsed().as_secs_f64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_problem_str;

    #[test]
    fn solves_n0_diagonal_n1_and_circle_polygon_sets_with_100_percent_validity() {
        // 1. Impossible piece -> instant n = 0
        let p_n0 = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [{"id": "C_BIG", "quantity": 1, "radius": 751}]}"#,
        )
        .unwrap();
        let out0 = solve_problem(
            &p_n0,
            &SolveConfig {
                time_limit_secs: 2.0,
                seed: 1,
            },
        );
        assert_eq!(out0.n, 0);
        assert!(out0.elapsed_secs < 0.05);

        // 2. Diagonal 6040 x 80 beam inside 6000 x 1500 -> n = 1!
        let p_diag = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "BEAM", "quantity": 1, "vertices": [[0,0],[6040,0],[6040,80],[0,80]]}
            ]}"#,
        )
        .unwrap();
        let out_diag = solve_problem(
            &p_diag,
            &SolveConfig {
                time_limit_secs: 4.0,
                seed: 7,
            },
        );
        assert!(out_diag.n >= 1, "expected >= 1 diagonal beam, got {}", out_diag.n);
        assert!(verify_solution(&p_diag, &out_diag.solution).valid);

        // 3. Official R1 + C1 example -> high n, 100% valid
        let p_spec = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "R1", "quantity": 2, "vertices": [[0,0],[60,0],[60,80],[0,80]]},
              {"id": "C1", "quantity": 1, "radius": 50}
            ]}"#,
        )
        .unwrap();
        let out_spec = solve_problem(
            &p_spec,
            &SolveConfig {
                time_limit_secs: 2.5,
                seed: 42,
            },
        );
        assert!(out_spec.n >= 350, "expected >= 350 sets, got {}", out_spec.n);
        assert!(verify_solution(&p_spec, &out_spec.solution).valid);
    }
}
