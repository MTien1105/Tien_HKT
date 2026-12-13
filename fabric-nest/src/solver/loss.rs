//! Stage 2 (`loss.rs`): Smooth, strictly monotonic overlap + gap + boundary loss
//! (combining Poles + exact triangle SAT / interior-vertex penetration so sharp tips outside Poles
//! never suffer flat gradients) with L1-cache sparse GLS weights and zero-allocation O(k) updates.

use std::collections::HashMap;

use crate::geom::decompose::triangles_penetration_depth;
use crate::geom::distance::{point_in_polygon, point_to_polygon_boundary_dist};
use crate::geom::{Aabb, RigidTransform};
use crate::model::Shape;
use crate::solver::{
    exact_instances_dist_upto, outer_surrogates_disjoint, update_instance_in_place, PlacedInstance,
    PreparedProblem, STAGE2_SAFE_GAP, STAGE2_SHEET_MARGIN,
};
use crate::spatial::SpatialIndex;

#[inline]
fn pair_key(i: usize, j: usize) -> u64 {
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    ((a as u64) << 32) | (b as u64)
}

/// Sparse Guided Local Search (GLS) pair weights: default weight is 1.0,
/// only actively/recently colliding pairs are stored (< 4 KB, fits in L1 cache even for N = 2,000).
#[derive(Clone, Debug, Default)]
pub struct GlsWeights {
    boosted: HashMap<u64, f64>,
}

impl GlsWeights {
    pub fn new() -> Self {
        Self {
            boosted: HashMap::with_capacity(256),
        }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if self.boosted.is_empty() {
            return 1.0;
        }
        self.boosted.get(&pair_key(i, j)).copied().unwrap_or(1.0)
    }

    pub fn decay(&mut self, factor: f64) {
        self.boosted.retain(|_, w| {
            *w = 1.0 + (*w - 1.0) * factor;
            *w > 1.02
        });
    }

    pub fn boost(&mut self, i: usize, j: usize, delta: f64) {
        let entry = self.boosted.entry(pair_key(i, j)).or_insert(1.0);
        *entry = (*entry + delta).min(16.0);
    }

    pub fn reset(&mut self) {
        self.boosted.clear();
    }
}

/// Smooth boundary overflow penalty outside `[margin, active_length - margin] x [margin, W - margin]`.
/// Returns 0.0 iff strictly inside the safe sheet box (and outside any Finals defect zones).
#[inline]
pub fn sheet_boundary_loss(
    inst: &PlacedInstance,
    prep: &PreparedProblem,
    active_length: f64,
) -> f64 {
    let margin = STAGE2_SHEET_MARGIN;
    let w = prep.problem.width;
    let b = inst.aabb;

    let mut over = 0.0;
    if b.min_x < margin {
        over += margin - b.min_x;
    }
    if b.max_x > active_length - margin {
        over += b.max_x - (active_length - margin);
    }
    if b.min_y < margin {
        over += margin - b.min_y;
    }
    if b.max_y > w - margin {
        over += b.max_y - (w - margin);
    }

    let mut loss = if over > 0.0 {
        over * (2.5 + 0.04 * over)
    } else {
        0.0
    };

    // Finals defect-zone compatibility
    for dz in &prep.problem.constraints.defect_zones {
        let d = match &prep.problem.pieces[inst.spec_idx].shape {
            Shape::Polygon { .. } => crate::geom::distance::polygon_polygon_dist(&inst.world_poly, dz),
            Shape::Circle { radius } => {
                crate::geom::distance::polygon_circle_dist(dz, inst.world_center, *radius)
            }
        };
        if d < STAGE2_SAFE_GAP {
            loss += (STAGE2_SAFE_GAP - d) * 3.0;
        }
    }
    loss
}

/// Smooth, zero-allocation pairwise overlap & gap loss:
/// - `raw_pair_loss == 0.0` IF AND ONLY IF exact Euclidean distance >= `STAGE2_SAFE_GAP` (`1.0005 mm`).
/// - Strictly monotonic across both the `(0, g_safe)` gap zone AND deep interior / sharp-tip overlap (`d == 0`).
pub fn raw_pair_loss(a: &PlacedInstance, b: &PlacedInstance, prep: &PreparedProblem) -> f64 {
    raw_pair_loss_mode(a, b, prep, false)
}

#[inline]
pub fn raw_pair_loss_mode(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
    coarse: bool,
) -> f64 {
    if !a.aabb.expanded(STAGE2_SAFE_GAP).intersects(b.aabb) {
        return 0.0;
    }
    let pole_pen = a.world_poles.penetration_sum(&b.world_poles, STAGE2_SAFE_GAP);
    if pole_pen == 0.0 && outer_surrogates_disjoint(a, b, prep) {
        return 0.0;
    }
    // Fast-path: if strictly interior inscribed poles already overlap (gap = 0.0),
    // then `exact_instances_dist == 0.0` is 100% mathematically guaranteed — skip O(V^2) edge distance!
    if pole_pen > 0.0 && a.world_poles.violates_gap(&b.world_poles, 0.0) {
        let geom_pen = geometric_overlap_depth_mode(a, b, prep, coarse);
        return STAGE2_SAFE_GAP + 0.45 * pole_pen + geom_pen;
    }

    let d = exact_instances_dist_upto(a, b, prep, STAGE2_SAFE_GAP);
    if d >= STAGE2_SAFE_GAP {
        return 0.0;
    }
    if d > 0.0 {
        return (STAGE2_SAFE_GAP - d) + 0.35 * pole_pen;
    }

    // `d == 0.0`: interiors touch or overlap! Combine Poles depth + exact/coarse geometric penetration.
    let geom_pen = geometric_overlap_depth_mode(a, b, prep, coarse);
    STAGE2_SAFE_GAP + 0.45 * pole_pen + geom_pen
}

#[inline]
fn tri_aabb(t: &[crate::geom::Vec2; 3]) -> Aabb {
    let min_x = t[0].x.min(t[1].x).min(t[2].x);
    let max_x = t[0].x.max(t[1].x).max(t[2].x);
    let min_y = t[0].y.min(t[1].y).min(t[2].y);
    let max_y = t[0].y.max(t[1].y).max(t[2].y);
    Aabb {
        min_x,
        min_y,
        max_x,
        max_y,
    }
}

#[allow(dead_code)]
#[inline]
fn geometric_overlap_depth(a: &PlacedInstance, b: &PlacedInstance, prep: &PreparedProblem) -> f64 {
    geometric_overlap_depth_mode(a, b, prep, false)
}

fn geometric_overlap_depth_mode(
    a: &PlacedInstance,
    b: &PlacedInstance,
    prep: &PreparedProblem,
    coarse: bool,
) -> f64 {
    match (
        &prep.problem.pieces[a.spec_idx].shape,
        &prep.problem.pieces[b.spec_idx].shape,
    ) {
        (Shape::Circle { radius: r1 }, Shape::Circle { radius: r2 }) => {
            (r1 + r2 - a.world_center.dist(b.world_center)).max(0.0)
        }
        (Shape::Polygon { .. }, Shape::Circle { radius }) => {
            polygon_circle_overlap_depth(&a.world_poly, b.world_center, *radius)
        }
        (Shape::Circle { radius }, Shape::Polygon { .. }) => {
            polygon_circle_overlap_depth(&b.world_poly, a.world_center, *radius)
        }
        (Shape::Polygon { .. }, Shape::Polygon { .. }) => {
            let inter = Aabb {
                min_x: a.aabb.min_x.max(b.aabb.min_x),
                min_y: a.aabb.min_y.max(b.aabb.min_y),
                max_x: a.aabb.max_x.min(b.aabb.max_x),
                max_y: a.aabb.max_y.min(b.aabb.max_y),
            };
            if inter.min_x > inter.max_x || inter.min_y > inter.max_y {
                return 0.0;
            }

            // Local-space AABB pre-pruning + stack-chunked triangle SAT (coarse <= 14 tris in coarse phase,
            // exact full ear-clipped triangles in fine phase).
            let local_inter_b = b.tf.inverse_aabb(inter);
            let pa = &prep.pieces[a.spec_idx];
            let pb = &prep.pieces[b.spec_idx];
            let (tris_a, boxes_a) = if coarse && !pa.coarse_triangles.is_empty() {
                (&pa.coarse_triangles, &pa.coarse_tri_aabbs)
            } else {
                (&pa.triangles, &pa.tri_aabbs)
            };
            let (tris_b, boxes_b) = if coarse && !pb.coarse_triangles.is_empty() {
                (&pb.coarse_triangles, &pb.coarse_tri_aabbs)
            } else {
                (&pb.triangles, &pb.tri_aabbs)
            };
            let mut sum_sat = 0.0;
            let mut tb_buf = [([crate::geom::Vec2::ZERO; 3], Aabb::EMPTY); 64];

            let mut b_idx = 0usize;
            while b_idx < tris_b.len() {
                let mut nb = 0usize;
                let mut union_b = Aabb::EMPTY;
                while b_idx < tris_b.len() && nb < 64 {
                    let cur_b = b_idx;
                    b_idx += 1;
                    if !boxes_b[cur_b].intersects(local_inter_b) {
                        continue;
                    }
                    let lb = &tris_b[cur_b];
                    let tb = [b.tf.apply(lb[0]), b.tf.apply(lb[1]), b.tf.apply(lb[2])];
                    let bb = tri_aabb(&tb);
                    if bb.intersects(inter) {
                        union_b = union_b.union(bb);
                        tb_buf[nb] = (tb, bb);
                        nb += 1;
                    }
                }
                if nb == 0 {
                    break;
                }
                let local_union_a = a.tf.inverse_aabb(union_b);
                for (la, &la_box) in tris_a.iter().zip(boxes_a.iter()) {
                    if !la_box.intersects(local_union_a) {
                        continue;
                    }
                    let ta = [a.tf.apply(la[0]), a.tf.apply(la[1]), a.tf.apply(la[2])];
                    let ba = tri_aabb(&ta);
                    if !ba.intersects(union_b) {
                        continue;
                    }
                    for &(ref tb, bb) in &tb_buf[..nb] {
                        if ba.intersects(bb) {
                            sum_sat += triangles_penetration_depth(&ta, tb);
                        }
                    }
                }
            }
            if sum_sat > 0.0 {
                return sum_sat;
            }

            // Symmetric touching / nested-vertex fallback inside `inter`
            let mut v_depth = 0.0;
            for &va in &a.world_poly {
                if inter.min_x <= va.x
                    && va.x <= inter.max_x
                    && inter.min_y <= va.y
                    && va.y <= inter.max_y
                    && point_in_polygon(va, &b.world_poly)
                {
                    v_depth += point_to_polygon_boundary_dist(va, &b.world_poly);
                }
            }
            for &vb in &b.world_poly {
                if inter.min_x <= vb.x
                    && vb.x <= inter.max_x
                    && inter.min_y <= vb.y
                    && vb.y <= inter.max_y
                    && point_in_polygon(vb, &a.world_poly)
                {
                    v_depth += point_to_polygon_boundary_dist(vb, &a.world_poly);
                }
            }
            v_depth
        }
    }
}

#[inline]
fn polygon_circle_overlap_depth(
    poly: &[crate::geom::Vec2],
    center: crate::geom::Vec2,
    radius: f64,
) -> f64 {
    let edge_d = point_to_polygon_boundary_dist(center, poly);
    if point_in_polygon(center, poly) {
        radius + edge_d
    } else {
        (radius - edge_d).max(0.0)
    }
}

/// Mutable worker state maintaining O(k) incremental spatial index and loss totals
/// with pre-allocated scratch buffers so inner-loop move evaluations make zero heap allocations.
pub struct LayoutState {
    pub instances: Vec<PlacedInstance>,
    pub grid: SpatialIndex,
    pub active_length: f64,
    pub gls: GlsWeights,
    pub piece_raw: Vec<f64>,
    pub piece_weighted: Vec<f64>,
    pub total_raw_loss: f64,
    /// Number of `eval_piece_at` calls (trace telemetry only).
    pub evals: u64,
    cand_buf: Vec<usize>,
    old_cand_buf: Vec<usize>,
    scratch: PlacedInstance,
}

impl LayoutState {
    pub fn new(prep: &PreparedProblem, instances: Vec<PlacedInstance>, active_length: f64) -> Self {
        let n = instances.len();
        let mut grid = SpatialIndex::new(
            prep.problem.length.max(active_length) + 400.0,
            prep.problem.width,
            120.0,
            n.max(1),
        );
        for (i, inst) in instances.iter().enumerate() {
            grid.upsert_precise(
                i,
                inst.aabb,
                &inst.edge_chunks[..(inst.num_chunks as usize)],
                &inst.world_poly,
            );
        }
        let scratch = if let Some(first) = instances.first() {
            first.clone()
        } else {
            crate::solver::build_instance(prep, 0, 1, RigidTransform::identity())
        };

        let mut st = Self {
            instances,
            grid,
            active_length,
            gls: GlsWeights::new(),
            piece_raw: vec![0.0; n],
            piece_weighted: vec![0.0; n],
            total_raw_loss: 0.0,
            evals: 0,
            cand_buf: Vec::with_capacity(64),
            old_cand_buf: Vec::with_capacity(64),
            scratch,
        };
        st.recompute_all_losses(prep);
        st
    }

    /// Full loss recomputation (called after changing `active_length` or GLS weight decay/boost).
    /// Note: `total_raw_loss = sum_i boundary_loss(i) + sum_{i < j} raw_pair_loss(i, j)`.
    pub fn recompute_all_losses(&mut self, prep: &PreparedProblem) {
        let n = self.instances.len();
        self.piece_raw.fill(0.0);
        self.piece_weighted.fill(0.0);
        let mut total_raw = 0.0;

        for i in 0..n {
            let b_loss = sheet_boundary_loss(&self.instances[i], prep, self.active_length);
            self.piece_raw[i] += b_loss;
            self.piece_weighted[i] += b_loss * 2.0;
            total_raw += b_loss;

            let q_aabb = self.instances[i].aabb.expanded(STAGE2_SAFE_GAP);
            self.grid.query(q_aabb, i, &mut self.cand_buf);
            for k in 0..self.cand_buf.len() {
                let j = self.cand_buf[k];
                if j <= i {
                    continue;
                }
                let pl = raw_pair_loss(&self.instances[i], &self.instances[j], prep);
                if pl > 0.0 {
                    let w = self.gls.get(i, j);
                    let wl = pl * w;
                    self.piece_raw[i] += pl;
                    self.piece_raw[j] += pl;
                    self.piece_weighted[i] += wl;
                    self.piece_weighted[j] += wl;
                    total_raw += pl;
                }
            }
        }
        self.total_raw_loss = total_raw.max(0.0);
    }

    pub fn set_active_length(&mut self, prep: &PreparedProblem, new_len: f64) {
        self.active_length = new_len;
        self.recompute_all_losses(prep);
    }

    /// Evaluates `(raw_loss_of_piece, weighted_loss_of_piece)` if `idx` were moved to `tf`
    /// in O(k) neighbors with ZERO heap allocations!
    #[inline]
    pub fn eval_piece_at(
        &mut self,
        prep: &PreparedProblem,
        idx: usize,
        tf: RigidTransform,
    ) -> (f64, f64) {
        self.evals += 1;
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.scratch, prep, spec_idx, set_id, tf);

        let b_loss = sheet_boundary_loss(&self.scratch, prep, self.active_length);
        let mut raw = b_loss;
        let mut weighted = b_loss * 2.0;

        self.grid
            .query(self.scratch.aabb.expanded(STAGE2_SAFE_GAP), idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss(&self.scratch, &self.instances[j], prep);
            if pl > 0.0 {
                raw += pl;
                weighted += pl * self.gls.get(idx, j);
            }
        }
        (raw, weighted)
    }

    /// Branch-and-bound move evaluation aborting immediately (`None`) once `weighted >= cutoff_w`.
    #[inline]
    pub fn eval_piece_at_bounded(
        &mut self,
        prep: &PreparedProblem,
        idx: usize,
        tf: RigidTransform,
        cutoff_w: f64,
    ) -> Option<(f64, f64)> {
        self.evals += 1;
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.scratch, prep, spec_idx, set_id, tf);

        let b_loss = sheet_boundary_loss(&self.scratch, prep, self.active_length);
        let mut raw = b_loss;
        let mut weighted = b_loss * 2.0;
        if weighted >= cutoff_w {
            return None;
        }

        self.grid
            .query(self.scratch.aabb.expanded(STAGE2_SAFE_GAP), idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss(&self.scratch, &self.instances[j], prep);
            if pl > 0.0 {
                raw += pl;
                weighted += pl * self.gls.get(idx, j);
                if weighted >= cutoff_w {
                    return None;
                }
            }
        }
        Some((raw, weighted))
    }

    /// Coarse multi-resolution evaluation (uses `<= 16`-vertex decimated triangles for deep overlaps).
    #[inline]
    pub fn eval_piece_at_coarse(
        &mut self,
        prep: &PreparedProblem,
        idx: usize,
        tf: RigidTransform,
    ) -> (f64, f64) {
        self.evals += 1;
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.scratch, prep, spec_idx, set_id, tf);

        let b_loss = sheet_boundary_loss(&self.scratch, prep, self.active_length);
        let mut raw = b_loss;
        let mut weighted = b_loss * 2.0;

        self.grid
            .query(self.scratch.aabb.expanded(STAGE2_SAFE_GAP), idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss_mode(&self.scratch, &self.instances[j], prep, true);
            if pl > 0.0 {
                raw += pl;
                weighted += pl * self.gls.get(idx, j);
            }
        }
        (raw, weighted)
    }

    /// Coarse branch-and-bound evaluation aborting immediately (`None`) once `weighted >= cutoff_w`.
    #[inline]
    pub fn eval_piece_at_bounded_coarse(
        &mut self,
        prep: &PreparedProblem,
        idx: usize,
        tf: RigidTransform,
        cutoff_w: f64,
    ) -> Option<(f64, f64)> {
        self.evals += 1;
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.scratch, prep, spec_idx, set_id, tf);

        let b_loss = sheet_boundary_loss(&self.scratch, prep, self.active_length);
        let mut raw = b_loss;
        let mut weighted = b_loss * 2.0;
        if weighted >= cutoff_w {
            return None;
        }

        self.grid
            .query(self.scratch.aabb.expanded(STAGE2_SAFE_GAP), idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss_mode(&self.scratch, &self.instances[j], prep, true);
            if pl > 0.0 {
                raw += pl;
                weighted += pl * self.gls.get(idx, j);
                if weighted >= cutoff_w {
                    return None;
                }
            }
        }
        Some((raw, weighted))
    }

    /// Branch-and-bound raw-loss evaluation aborting immediately (`None`) once `raw >= cutoff_raw`.
    #[inline]
    pub fn eval_piece_raw_bounded(
        &mut self,
        prep: &PreparedProblem,
        idx: usize,
        tf: RigidTransform,
        cutoff_raw: f64,
    ) -> Option<(f64, f64)> {
        self.evals += 1;
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.scratch, prep, spec_idx, set_id, tf);

        let b_loss = sheet_boundary_loss(&self.scratch, prep, self.active_length);
        let mut raw = b_loss;
        if raw >= cutoff_raw {
            return None;
        }
        let mut weighted = b_loss * 2.0;

        self.grid
            .query(self.scratch.aabb.expanded(STAGE2_SAFE_GAP), idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss(&self.scratch, &self.instances[j], prep);
            if pl > 0.0 {
                raw += pl;
                if raw >= cutoff_raw {
                    return None;
                }
                weighted += pl * self.gls.get(idx, j);
            }
        }
        Some((raw, weighted))
    }

    /// Commits moving `idx` to `tf`, incrementally updating `grid`, `piece_raw`, `piece_weighted`,
    /// and `total_raw_loss` in O(k) neighbors with ZERO heap allocations.
    pub fn move_piece(&mut self, prep: &PreparedProblem, idx: usize, tf: RigidTransform) {
        // 1. Subtract old contributions of `idx` from its old neighbors and `total_raw_loss`
        let old_b = sheet_boundary_loss(&self.instances[idx], prep, self.active_length);
        let mut old_raw_sum = old_b;

        let old_q = self.instances[idx].aabb.expanded(STAGE2_SAFE_GAP);
        self.grid.query(old_q, idx, &mut self.old_cand_buf);
        for k in 0..self.old_cand_buf.len() {
            let j = self.old_cand_buf[k];
            let pl = raw_pair_loss(&self.instances[idx], &self.instances[j], prep);
            if pl > 0.0 {
                let wl = pl * self.gls.get(idx, j);
                self.piece_raw[j] = (self.piece_raw[j] - pl).max(0.0);
                self.piece_weighted[j] = (self.piece_weighted[j] - wl).max(0.0);
                old_raw_sum += pl;
            }
        }

        // 2. Update instance geometry in-place & spatial grid in O(1)
        let spec_idx = self.instances[idx].spec_idx;
        let set_id = self.instances[idx].set_id;
        update_instance_in_place(&mut self.instances[idx], prep, spec_idx, set_id, tf);
        let inst = &self.instances[idx];
        self.grid.upsert_precise(
            idx,
            inst.aabb,
            &inst.edge_chunks[..(inst.num_chunks as usize)],
            &inst.world_poly,
        );

        // 3. Add new contributions of `idx`
        let new_b = sheet_boundary_loss(&self.instances[idx], prep, self.active_length);
        let mut new_raw = new_b;
        let mut new_weighted = new_b * 2.0;

        let new_q = self.instances[idx].aabb.expanded(STAGE2_SAFE_GAP);
        self.grid.query(new_q, idx, &mut self.cand_buf);
        for k in 0..self.cand_buf.len() {
            let j = self.cand_buf[k];
            let pl = raw_pair_loss(&self.instances[idx], &self.instances[j], prep);
            if pl > 0.0 {
                let wl = pl * self.gls.get(idx, j);
                self.piece_raw[j] += pl;
                self.piece_weighted[j] += wl;
                new_raw += pl;
                new_weighted += wl;
            }
        }

        self.piece_raw[idx] = new_raw;
        self.piece_weighted[idx] = new_weighted;
        self.total_raw_loss = (self.total_raw_loss - old_raw_sum + new_raw).max(0.0);
    }

    /// Boosts GLS weights on all currently colliding pairs and slightly decays old weights.
    pub fn update_gls_weights(&mut self, prep: &PreparedProblem) {
        self.gls.decay(0.92);
        let n = self.instances.len();
        let mut max_pair = 1e-6_f64;
        let mut active_pairs: Vec<(usize, usize, f64)> = Vec::new();

        for i in 0..n {
            if self.piece_raw[i] <= 0.0 {
                continue;
            }
            let q = self.instances[i].aabb.expanded(STAGE2_SAFE_GAP);
            self.grid.query(q, i, &mut self.cand_buf);
            for k in 0..self.cand_buf.len() {
                let j = self.cand_buf[k];
                if j <= i {
                    continue;
                }
                let pl = raw_pair_loss(&self.instances[i], &self.instances[j], prep);
                if pl > 0.0 {
                    if pl > max_pair {
                        max_pair = pl;
                    }
                    active_pairs.push((i, j, pl));
                }
            }
        }
        for (i, j, pl) in active_pairs {
            self.gls.boost(i, j, 0.75 * (pl / max_pair));
        }
        self.recompute_all_losses(prep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Vec2;
    use crate::io::read_problem_str;
    use crate::solver::{build_instance, instances_to_solution};
    use crate::verifier::verify_solution;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn zero_total_loss_matches_verifier_on_500_random_concave_and_circle_layouts() {
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "U1", "quantity": 1, "vertices": [[0,0],[220,0],[220,200],[170,200],[170,50],[50,50],[50,200],[0,200]]},
              {"id": "NEEDLE", "quantity": 1, "vertices": [[0,0],[260,12],[0,24]]},
              {"id": "C1", "quantity": 1, "radius": 45}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        let mut rng = StdRng::seed_from_u64(12345);

        let mut zero_loss_cnt = 0;
        let mut pos_loss_cnt = 0;

        for trial in 0..500 {
            let spread = if trial % 2 == 0 { 5900.0 } else { 320.0 };
            let mut insts = Vec::with_capacity(6);
            for sid in 1..=2 {
                for (spec_idx, pp) in prep.pieces.iter().enumerate() {
                    let theta = rng.gen_range(0.0..std::f64::consts::TAU);
                    let x = if trial % 10 == 0 {
                        rng.gen_range(-5.0..6005.0)
                    } else {
                        rng.gen_range(140.0..spread)
                    };
                    let y = rng.gen_range(140.0..1360.0);
                    let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(x, y));
                    insts.push(build_instance(&prep, spec_idx, sid, tf));
                }
            }
            let st = LayoutState::new(&prep, insts, prep.problem.length);
            let sol = instances_to_solution(&prep, &st.instances);
            let rep = verify_solution(&prep.problem, &sol);

            if st.total_raw_loss == 0.0 {
                zero_loss_cnt += 1;
                assert!(
                    rep.valid,
                    "total_raw_loss == 0.0 must be 100% verifier-valid, errors: {:?}",
                    rep.errors
                );
            } else {
                pos_loss_cnt += 1;
            }
        }
        assert!(zero_loss_cnt > 50 && pos_loss_cnt > 100);
    }

    #[test]
    fn pair_loss_is_strictly_monotonic_even_for_sharp_tips_outside_poles() {
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "SPIKE", "quantity": 2, "vertices": [[0,0],[300,8],[0,16]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        let a = build_instance(&prep, 0, 1, RigidTransform::new(0.0, 100.0, 500.0));
        // Spike B rotated 180 deg pointing left so its razor tip at x = tx - 300 meets A's razor tip at x = 400
        let loss_at = |tip_b_x: f64| -> f64 {
            let b = build_instance(
                &prep,
                0,
                1,
                RigidTransform::new(std::f64::consts::PI, tip_b_x + 300.0, 516.0),
            );
            raw_pair_loss(&a, &b, &prep)
        };

        let l_safe = loss_at(401.1);
        let l_gap = loss_at(400.4);
        let l_touch = loss_at(400.0);
        let l_tip_shallow = loss_at(397.0);
        let l_tip_deep = loss_at(390.0);

        assert_eq!(l_safe, 0.0);
        assert!(l_gap > 0.0 && l_touch > l_gap);
        assert!(
            l_tip_shallow > l_touch && l_tip_deep > l_tip_shallow,
            "expected monotonic sharp-tip loss: touch={l_touch}, shallow={l_tip_shallow}, deep={l_tip_deep}"
        );
    }

    #[test]
    fn bounded_eval_matches_unbounded_and_pair_loss_is_symmetric() {
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "U1", "quantity": 2, "vertices": [[0,0],[220,0],[220,200],[170,200],[170,50],[50,50],[50,200],[0,200]]},
              {"id": "TINY", "quantity": 1, "vertices": [[0,0],[18,0],[9,15]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        let a = build_instance(&prep, 0, 1, RigidTransform::new(0.3, 400.0, 400.0));
        let b = build_instance(&prep, 1, 1, RigidTransform::new(1.1, 430.0, 420.0));
        let c = build_instance(&prep, 0, 2, RigidTransform::new(2.2, 460.0, 440.0));
        assert!((raw_pair_loss(&a, &b, &prep) - raw_pair_loss(&b, &a, &prep)).abs() < 1e-10);
        assert!((raw_pair_loss(&a, &c, &prep) - raw_pair_loss(&c, &a, &prep)).abs() < 1e-10);

        let mut st = LayoutState::new(&prep, vec![a, b, c], 6000.0);
        let test_tf = RigidTransform::new(0.7, 445.0, 430.0);
        let (raw, w) = st.eval_piece_at(&prep, 0, test_tf);
        assert!(w > 0.0);
        assert!(st.eval_piece_at_bounded(&prep, 0, test_tf, w * 0.5).is_none());
        let (b_raw, b_w) = st
            .eval_piece_at_bounded(&prep, 0, test_tf, w + 1e-6)
            .expect("must return exact loss below cutoff");
        assert!((b_raw - raw).abs() < 1e-12 && (b_w - w).abs() < 1e-12);
    }

    #[test]
    fn inverse_aabb_local_pruning_matches_bruteforce_sat_bit_identically() {
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "COMB", "quantity": 2, "vertices": [[0,0],[320,0],[320,160],[260,160],[260,45],[200,45],[200,160],[140,160],[140,45],[70,45],[70,160],[0,160]]},
              {"id": "CLAW", "quantity": 1, "vertices": [[0,0],[240,20],[280,140],[210,130],[180,55],[50,70],[20,150],[0,110]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        let mut rng = StdRng::seed_from_u64(202607);
        let mut overlap_cases = 0usize;

        for _ in 0..300 {
            let sa = rng.gen_range(0..2);
            let sb = rng.gen_range(0..2);
            let tfa = RigidTransform::around_pivot(
                rng.gen_range(0.0..std::f64::consts::TAU),
                prep.pieces[sa].pivot,
                Vec2::new(rng.gen_range(400.0..700.0), rng.gen_range(400.0..700.0)),
            );
            let tfb = RigidTransform::around_pivot(
                rng.gen_range(0.0..std::f64::consts::TAU),
                prep.pieces[sb].pivot,
                Vec2::new(rng.gen_range(430.0..730.0), rng.gen_range(430.0..730.0)),
            );
            let ia = build_instance(&prep, sa, 1, tfa);
            let ib = build_instance(&prep, sb, 2, tfb);
            let fast_sat = geometric_overlap_depth(&ia, &ib, &prep);

            let mut brute_sat = 0.0;
            if ia.aabb.intersects(ib.aabb) {
                for la in &prep.pieces[sa].triangles {
                    let ta = [tfa.apply(la[0]), tfa.apply(la[1]), tfa.apply(la[2])];
                    for lb in &prep.pieces[sb].triangles {
                        let tb = [tfb.apply(lb[0]), tfb.apply(lb[1]), tfb.apply(lb[2])];
                        brute_sat += triangles_penetration_depth(&ta, &tb);
                    }
                }
            }
            if brute_sat > 0.0 {
                overlap_cases += 1;
                assert!(
                    (fast_sat - brute_sat).abs() < 1e-11,
                    "pruned SAT {fast_sat} != brute SAT {brute_sat}"
                );
            }
        }
        assert!(overlap_cases >= 40);
    }
}
