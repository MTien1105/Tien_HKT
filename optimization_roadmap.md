# `fabric-nest` — Extreme Optimization & Vulnerability Fix Roadmap

**Current Baseline (V2):**
- 17-file `train/` benchmark (30s cap): `226` total sets, **`67.15%` average utilization**.
- `stress_tests/` (52 files): `1380` total sets, `100%` valid.

**Objective:** Close architectural blind spots to push average garment utilization from `~67%` toward **`74%–80%+`**, while protecting the **runtime tie-breaker** (`WA` ties within `0.01 mm²` are decided by execution time).

---

## 1. [Critical / Quick Win] Stage 1A & 1B Tie-Break by `used_max_x` (Compactness)

- **Location:** `fabric-nest/src/solver/mod.rs` (`solve_problem`, Stage 1A lines 448–462 & Stage 1B lines 469–479)
- **Vulnerability:**
  `solve_problem` fans out Stage 1A (`tiling::solve_periodic_tiling`) across 4 angle strides (`0..4`), but only updates `best_insts` when `n_cand > best_n`:
  ```rust
  if n_cand > best_n { ... }
  ```
  If `stride = 0` achieves `n = 12` using `5880 mm` of sheet length and `stride = 2` achieves `n = 12` using `5150 mm`, the solver discards `stride = 2`. Stage 1B (`lines 474–478`) has the same `rep.n > best_n` check. Stage 2 (`smart_insert_set_into_layout`) then inherits a bloated layout with far less contiguous slack at the right tail.
- **Fix:**
  Compute `used_max_x = cand.iter().map(|i| i.aabb.max_x).fold(0.0_f64, f64::max)`. Rank both Stage 1A and Stage 1B candidates by `(n_cand, -used_max_x)` (update whenever `n_cand > best_n || (n_cand == best_n && used_max_x + 1e-3 < best_used_max_x)`).
- **Expected Impact:** Immediate higher-quality seed for Stage 2 `n + 1` insertion with zero runtime cost.

---

## 2. [High Impact on `n`] Upgrade `pack_compact_block` from Single-Shot Greedy to Pitch-Minimizing Local Search

- **Location:** `fabric-nest/src/solver/tiling.rs` (`pack_compact_block`, lines 187–228)
- **Vulnerability:**
  `pack_compact_block` determines the periodic block (`k = 1..4` sets) that gets replicated across the entire `6000 mm` sheet. Currently, it runs **only one deterministic greedy pass** sorted by descending area (`items.sort_by(...)`) with fixed `angle_stride + idx`. A suboptimal angle or order on the first two large pieces inflates every periodic copy's `pitch` by `50–150 mm`, easily losing `1–2` full sets over `6000 mm`. Furthermore, `SelfPairTemplate` (`pair::discover_self_pairs`) is not utilized inside `pack_compact_block`.
- **Fix:**
  1. Allocate a tight `150–350 ms` local search budget per `(k, stride)` block to swap piece ordering and perturb piece angles (`candidate_angles`) inside the small `k`-set block.
  2. Optimize directly for **periodic `pitch`** (via `find_interlocking_pitch`) rather than just single-block `block_span`.
  3. Allow `SelfPairTemplate` pairs to be placed as pre-interlocked units inside `pack_compact_block`.
- **Expected Impact:** `+2% to +5%` utilization on periodic-friendly garment sets in Stage 1A before Stage 2 even starts.

---

## 3. [High Impact on `n`] Allow Micro-Rotation During `compact_valid_layout_left`

- **Location:** `fabric-nest/src/solver/sparrow.rs` (`compact_valid_layout_left`, lines 207–280)
- **Vulnerability:**
  Before attempting level `n_target = best_n + 1`, `compact_valid_layout_left` slides every piece leftward (`-x`) and toward the nearest `y`-wall, but **locks `theta` completely**:
  ```rust
  let theta = state.instances[idx].tf.theta;
  ```
  When a piece hits a slanted edge of a neighbor to its left, translation alone stalls—even though rotating by `±1.5°` to `±5°` would let it slide `20–80 mm` further left.
- **Fix:**
  After the fast fixed-angle `(-x, y)` pass, run one lightweight second pass over pieces (left-to-right) testing small angle deltas `[-4.0°, -1.5°, +1.5°, +4.0°]` paired with binary-search `-x` sliding under `eval_piece_at(...) == 0.0`.
- **Expected Impact:** Frees trapped diagonal slack into the right tail for `smart_insert_set_into_layout` at minimal CPU cost (`~10–40 ms`).

---

## 4. [3x–5x Speedup in Stage 2] Multi-Resolution Polygon Geometry for Coarse Overlap Loss

- **Location:** `fabric-nest/src/solver/loss.rs` & `fabric-nest/src/geom/decompose.rs`
- **Vulnerability:**
  Garment polygons have up to `96` vertices (`256` max in final round). Ear-clipping produces up to `V - 2` triangles per piece. When two `80`-vertex pieces overlap in `geometric_overlap_depth`, triangle-triangle SAT checks up to `78 × 78 = 6,084` triangle pairs on a single collision check. Even with AABB filtering, deep overlaps during Stage 2 coarse separation (`piece_raw > 12.0`) burn massive CPU time.
- **Fix:**
  Precompute a **coarse simplified polygon** (e.g., `<= 14–16` vertices via Visvalingam-Whyatt or Douglas-Peucker, bounded conservatively) and its `<= 12–14` triangles on `PreparedPiece`:
  - During `coordinate_descent_piece` coarse phase (`piece_raw > 12.0`), evaluate `raw_pair_loss` using the coarse triangle set (or Poles + coarse SAT).
  - Automatically switch to full-resolution exact triangles when `piece_raw <= 12.0` (fine phase) and for all final validity checks (`verify_solution`).
- **Expected Impact:** `3x–5x` higher Sparrow iteration throughput per second, allowing much deeper search within `10–30s`.

---

## 5. [Tie-Break Protection] Adaptive Early Stopping in `LevelShared::new` / `should_stop`

- **Location:** `fabric-nest/src/solver/sparrow.rs` (`LevelShared::new`, line 66; `should_stop`, lines 74–95)
- **Vulnerability:**
  Currently:
  ```rust
  allow_early_stop: prev_utilization >= 0.78,
  ```
  When `prev_utilization < 0.78`, Stage 2 **never stops early** until `hard_deadline` (`105s`). On irregular/bulky pattern sets whose true geometric packing ceiling is `64%–73%`, all 20 threads burn the entire `105s` budget even if `global_min_loss` has been hopelessly stuck for 60+ seconds. Under competition tie-break rules (`same WA => faster runtime wins`), burning `105s` loses against any solver finishing in `10–20s`.
- **Fix:**
  Replace the hard `0.78` gate with loss-aware adaptive stopping:
  - **Near-feasible (`cur_min < stagnation_loss_floor * 1.5`):** Keep running up to `hard_deadline` regardless of utilization—a valid `n + 1` solution is within reach.
  - **StripShrink guard:** `sparrow.rs:546` only calls `shared.report_loss` when `state.active_length <= sheet_l + 1e-9`. Also report (or block early-stop) when any `StripShrink` worker has `active_length <= sheet_l * 1.015` and `total_raw_loss < stagnation_loss_floor`, so near-feasible shrink workers are never killed prematurely.
  - **Hopelessly stalled (`cur_min > stagnation_loss_floor * 4.0`):** Allow early stop once at least `max(12s, 20% of budget)` has elapsed AND `cur_min` has not dropped by `>= 1.5%` over `stagnation_window_ms`.
- **Expected Impact:** Preserves `n` on tight near-miss cases while cutting wasted runtime from `105s` down to `~15–25s` on impossible `n + 1` levels.

---

## 6. [Ceiling Breaker] Asymmetric Pocket Filling (`Conv(A) \ A` Composite Pieces)

- **Location:** `fabric-nest/src/solver/pair.rs` & `fabric-nest/src/solver/mod.rs` (`PreparedProblem::new`)
- **Vulnerability:**
  `discover_self_pairs` only pairs identical shapes at `180°`. However, real trouser patterns have deep concave regions (crotch/waist curves), while sets also contain small pieces (pockets, waistbands, circles). Those small pieces can sit completely inside the convex-hull concavity (`Conv(A) \ A`) of a large piece for **zero additional bounding area**.
- **Fix:**
  1. During preprocessing, compute `Conv(A)` for large concave pieces (`area / conv_area < 0.85`).
  2. Identify pocket regions where `Area(pocket) > Area(small_piece_padded)`.
  3. Attempt to nest small pieces (`quantity`-matched) inside the pocket with exact gap `>= 1.001 mm` and bind them as an optional **Composite Piece** for Stage 1A/1B (while still allowing Stage 2 Sparrow to unbind them if independent movement helps).
- **Expected Impact:** Effectively eliminates small-piece space overhead on concave-heavy garment sets.

---

## 7. [Critical Bug Fix / High Impact on `n`] Remove Unplaced Placeholders from Grid During `smart_insert_set_into_layout` & `ruin_and_recreate_hotspot`

- **Location:** `fabric-nest/src/solver/sparrow.rs` (`smart_insert_set_into_layout`, lines 1109–1186; `ruin_and_recreate_hotspot`, lines 1029–1082)
- **Vulnerability:**
  1. In `smart_insert_set_into_layout`, all `pieces_per_set` new pieces are pre-inserted into `LayoutState` stacked on top of each other at `(hx, mid_y)` on the right edge **before** placing them one by one. Those unplaced placeholders inflate `fine_counts` in the right tail (causing `sample_sparsest_points` to avoid the open right tail!) and create **phantom collisions** in `eval_piece_at` for the first large pieces trying to land in the right tail.
  2. Similarly, `ruin_and_recreate_hotspot` selects `ruin_k` (4–10) pieces to recreate, but never removes them from `state.grid` before re-inserting them—so piece #1 still collides with the other `ruin_k - 1` doomed pieces around it.
- **Fix:**
  1. In `smart_insert_set_into_layout`, call `state.grid.remove(idx)` for all `idx in start_idx..total` before the placement loop, then `state.grid.upsert(idx, ...)` (via `move_piece`) only after each piece is placed; run `recompute_all_losses` once at the end.
  2. In `ruin_and_recreate_hotspot`, `grid.remove(p_idx)` for all `ruin_k` selected pieces first, sort them by **descending area**, and re-insert largest-first into the cleared cavity + `coordinate_descent_piece`.
- **Expected Impact:** Dramatically lowers initial overlap loss for 80%+ of Stage 2 workers (`SmartInSheet`, `StripShrink`, `PeriodicBlock`) and multiplies LNS escape power.

---

## 8. [2x–3x Speedup + Bug Fix] Branch-and-Bound Early Exit in `eval_piece_at` & Fix `step_by` Triangle Skipping in `loss.rs`

- **Location:** `fabric-nest/src/solver/loss.rs` (`eval_piece_at`, lines 311–336; `geometric_overlap_depth`, lines 164–183)
- **Vulnerability:**
  1. **No Cutoff in `eval_piece_at`:** `try_global_jump` and `coordinate_descent_piece` only accept moves with `w < best_w`, yet `eval_piece_at` always evaluates **every** neighbor in `cand_buf` even after the first 1–2 neighbors already exceed `best_w`.
  2. **Flat-Gradient Bug + Redundant Transform in `geometric_overlap_depth`:**
     - `tris_a.iter().step_by(step_a)` skips up to 2/3 of triangles on 72–96 vertex polygons (`step_a = 3`), causing missed overlaps and non-monotonic gradients when only skipped triangles intersect.
     - `b.tf.apply(lb[0..2])` is recomputed inside the inner loop `|tris_a| × |tris_b|` times instead of transforming `b`'s triangles once (`O(|tris_a| + |tris_b|)`).
- **Fix:**
  1. Add `eval_piece_at_bounded(&mut self, prep, idx, tf, cutoff_w: f64)` that aborts immediately when `b_loss * 2.0 >= cutoff_w` or `weighted >= cutoff_w` (cuts 40%–65% of `raw_pair_loss` calls with zero mathematical change).
  2. Pair with Patch 4: use full coarse-hull/simplified triangles in coarse phase and **all** triangles (pre-transformed once per piece, never `step_by`-skipped) in fine phase.
- **Expected Impact:** `2x–3x` faster Stage 2 evaluations AND eliminates sharp-tip gradient glitches on 60–256 vertex polygons.

---

## 9. [High Impact on `n`] Tangential / Edge-Aligned Slide in Fine Phase & Rotation-Aware `try_swap_escape`

- **Location:** `fabric-nest/src/solver/sparrow.rs` (`coordinate_descent_piece`, lines 870–879; `try_swap_escape`, lines 938–997)
- **Vulnerability:**
  1. In Phase 2 fine descent (`cur_raw <= 12.0`), pieces only probe 8 fixed compass directions (`0°, 45°, 90°, ...`). When a garment piece is wedged against a slanted edge at e.g. `23°`, axis-aligned moves collide immediately instead of sliding tangentially along the edge.
  2. `try_swap_escape` swaps positions of two different-type pieces `A` and `B` while **freezing their original angles** (`tf_a_old.theta`, `tf_b_old.theta`) and rejecting immediately without testing `±180°` or a quick local settle. On left/right mirrored trouser panels, swapping with a `180°` flip is often the key move.
- **Fix:**
  1. In `coordinate_descent_piece` fine phase, add 2 tangential slide directions aligned with the piece's primary hull edge (`±(cos θ_e, sin θ_e)`) or perpendicular to the nearest colliding neighbor's centroid vector.
  2. In `try_swap_escape`, test `[theta, theta + PI]` for the swapped pair (or run 1 cheap coarse pass if close) before reverting.
- **Expected Impact:** Faster convergence through narrow diagonal corridors and better exploitation of left/right trouser panel pairs.

---

## 10. [High Impact on `n` for Medium/Large Sets] Upgrade `PeriodicBlock` Worker & Fix Multi-Copy Pitch Overlap

- **Location:** `fabric-nest/src/solver/sparrow.rs` (`assign_worker_kind`, line 377; `build_periodic_block_sparrow_seed`, lines 1283–1447) & `fabric-nest/src/solver/tiling.rs` (`find_interlocking_pitch`, lines 139–171)
- **Vulnerability:**
  1. `find_interlocking_pitch` only checks `mult in [1.0, 2.0]` (and `sparrow.rs:1387` only checks `mult = 1.0`). When `block_span > 2 * pitch` (e.g., `k = 4` with long pieces interlocking across 3 copies), copy `c` can collide with copy `c + 3`, causing `verify_solution` to **reject the entire tiling candidate** instead of nudging `pitch`.
  2. `tiling.rs:109, 162` and `sparrow.rs:1375, 1395, 1427` call `build_instance` (recomputing trig + full polygon/pole/chunk transforms) instead of `translate_instance`.
  3. `build_periodic_block_sparrow_seed` initializes randomly (ignoring Stage 1A's best block), lacks GLS/Ruin inside its `1600 ms` loop, and is gated behind `total_pieces > 400` even though `train/` sets with `150–400` pieces also benefit heavily.
- **Fix:**
  1. Check all `mult = 1..=((block_span / dx).ceil() as usize).max(1)` in both `tiling.rs` and `sparrow.rs`, and replace `build_instance` with `translate_instance` on pure x-shifts.
  2. Enable `PeriodicBlock` for `total_pieces >= 180` (with `n_target >= 6`), seed from Stage 1A's best block + add lightweight GLS boost inside the block-shrinking loop.
- **Expected Impact:** Prevents silent candidate rejections on `k = 3, 4` tilings and unlocks stronger periodic seeds on medium-sized garment sets.

---

## 11. [Hard Competition Safety — Zero-DQ Guard] Strict Deadline Checks Inside Heavy Loops & Exact Diagonal `piece_fits_sheet`

- **Location:**
  - `fabric-nest/src/solver/tiling.rs` (`pack_compact_block`, `try_append_one_tail_set`)
  - `fabric-nest/src/solver/sparrow.rs` (`compact_valid_layout_left`, `smart_insert_set_into_layout`, `ruin_and_recreate_hotspot`, `LevelShared::should_stop`)
  - `fabric-nest/src/geom/offset.rs` (`piece_fits_sheet`, lines 165–171)
- **Exam Rule Risk:**
  Per the official rules (`02 - Đề thi IT Hackathon 2026.docx`), **any test exceeding 2 minutes (120s) is scored as invalid (`WA = L × W`)**. Currently:
  1. `pack_compact_block`, `try_append_one_tail_set`, `compact_valid_layout_left`, `smart_insert_set_into_layout`, and `ruin_and_recreate_hotspot` **do not check `deadline` / `should_stop()`** internally. On hidden/Finals tests with `40` pieces × `256` vertices, a single unguarded call near the `105s` soft limit can overrun `120s` and cause a catastrophic `WA = 9,000,000 mm²` penalty.
  2. `piece_fits_sheet` scans `[0, pi/2]` in `0.25°` steps (`steps = 360`), which can miss ultra-tight diagonal beams (e.g. `6180 × 10 mm` inside `6000 × 1500 mm`) whose feasible angle window is `< 0.25°`, falsely returning `n = 0`.
  3. In Patch 5 (Adaptive Early Stopping), `StripShrink` workers with `active_length > sheet_l` do not call `shared.report_loss` (`sparrow.rs:546`), so a near-feasible `StripShrink` worker (`active_length = 6020 mm`, `loss = 0.5`) could be killed prematurely unless `LevelShared` also tracks near-sheet `StripShrink` progress.
- **Fix:**
  1. Pass `deadline` / `shared` into all 5 heavy loops and check `Instant::now() >= deadline` (or `shared.should_stop()`) every piece/iteration.
  2. In `piece_fits_sheet`, explicitly test `atan2(W, L)` relative to the hull's longest diameter/edge and run a 1D golden-section refinement around the best coarse angle.
  3. Also tie-break Stage 1B (`solver/mod.rs:474`) by `(rep.n, -used_max_x)` (not just Stage 1A) when `rep.n == best_n`.
- **Expected Impact:** Guarantees hard `< 120s` compliance on worst-case 256-vertex Finals tests and prevents false `n = 0` or premature `StripShrink` cutoffs.

---

## Recommended Execution Order

1. **Patch 1 (`used_max_x` tie-break in Stage 1A & 1B) + Patch 7 (remove unplaced placeholders in `smart_insert` & `ruin_and_recreate`)** — low risk, immediate `n` and seed-quality jump.
2. **Patch 11 (hard deadline guards + exact diagonal `piece_fits_sheet`)** — guarantees zero timeout DQs on 256-vertex hidden tests.
3. **Patch 8 (`eval_piece_at_bounded` early-exit + fix `step_by` triangle bug & redundant transform) + Patch 4 (coarse/fine multi-res SAT)** — `3x–6x` Stage 2 throughput boost + cleaner gradients.
4. **Patch 3 (2-pass micro-rotation compaction) + Patch 5 (loss-aware adaptive early stop with `StripShrink` guard)** — improves both `n` and tie-break runtime.
5. **Patch 9 (tangential slide + rotation-aware swap) + Patch 10 (PeriodicBlock + `mult` pitch fix + `translate_instance`)** — unlocks trapped diagonal layouts and medium/large periodic sets.
6. **Patch 2 (block local search) + Patch 6 (pocket composites)** — raises the geometric utilization ceiling past `74%–80%+`.

## Self-Fix Bug & Upgrade Checklist (Completed in V4)

- [x] Bug (Phantom Collisions in `sparrow.rs`): Remove unplaced `start_idx..total` placeholders from `state.grid` before `smart_insert_set_into_layout` loop and `recompute_all_losses`; re-insert one by one.
- [x] Bug (Phantom Collisions in `sparrow.rs`): `grid.remove` all `ruin_k` pieces in `ruin_and_recreate_hotspot`, sort descending by area, `recompute_all_losses`, then recreate largest-first.
- [x] Bug (Skipped Triangles + O(N^2) Transform in `loss.rs`): Remove `step_by` triangle/vertex skipping, make `geometric_overlap_depth` symmetric, and pre-filter `b`'s triangles once against `a.aabb ∩ b.aabb` in stack chunks (preserving exact `move_piece` incremental subtraction invariants without coarse/fine loss drift).
- [x] Bug (Multi-Copy Pitch Overlap in `tiling.rs` & `sparrow.rs`): Check `mult = 1..=((block_span / dx).ceil() as usize).clamp(1, 8)` and use `translate_instance` instead of `build_instance` on pure x-shifts.
- [x] Bug (Timeout DQ Risk > 120s in `mod.rs`, `tiling.rs`, `sparrow.rs`): Cap internal deadline to 115s near the 120s exam limit and add `deadline` / `shared.should_stop()` checks inside `pack_compact_block_variant`, `find_interlocking_pitch`, `try_append_one_tail_set`, `compact_valid_layout_left`, `smart_insert_set_into_layout`, and `ruin_and_recreate_hotspot`.
- [x] Bug (False `n = 0` on Tight Diagonal in `geom/offset.rs` & `pair.rs`): Add exact `atan2(W, L)` chord/edge checks + 32-step 1D golden-section refinement in `piece_fits_sheet` and `compute_candidate_angles`.
- [x] Bonus Bug Discovered During Audit (1-ULP Boundary Rejection & `.min` Jump in `tiling.rs` / `constructive.rs`): Add `1e-6` padding to `off_x`/`off_y` so `proto.aabb.min + off >= margin` never fails IEEE-754 rounding at `x0 = 0`, and switch `place_leftmost_exact` obstacle jump from `.min` to `.max` with fair per-`k` time slices.
- [x] Upgrade (Patch 1 in `solver/mod.rs` & `constructive.rs`): Tie-break Stage 1A & 1B by `(n, -used_max_x)` and select minimum `used_max_x` strategy on low-piece-count sets (`<= 220` pieces).
- [x] Upgrade (Patch 8 + 4 in `loss.rs`): Add `eval_piece_at_bounded` and `eval_piece_raw_bounded` early exits + two-sided AABB-pruned stack-chunked triangle SAT.
- [x] Upgrade (Patch 3 + 5 in `sparrow.rs`): 2-pass micro-rotation in `compact_valid_layout_left` (respecting `RotationPolicy`) + loss-aware adaptive early stop with near-sheet `StripShrink` guard.
- [x] Upgrade (Patch 9 + 10 in `sparrow.rs`): Hull-edge tangential/normal slides in fine descent, `+-180 deg` swap in `try_swap_escape`, and `PeriodicBlock` warm-started from Stage 1A's block packer for `total_pieces >= 180`.
- [x] Upgrade (Patch 2 + 6 in `tiling.rs`, `constructive.rs`, `pair.rs`): Multi-variant pitch-minimizing block search + width-filling `k_fill` for tiny-piece sets + asymmetric pocket mates (`Conv(Host) \ Host`) with fast inscribed-circle clearance gate.

## Verified V4 Benchmark Results

- Unit tests (`cargo test --release --offline`): `25/25` passed (`22` library tests + `3` CLI tests), `0` compiler warnings.
- `stress_tests/` (`52` files, `--time-limit 2.5 --seed 42`): `52/52` (`100%`) valid, `total_n = 1,453` (up from V2 `1,380` and V3 `1,388`), `total_WA = 148,344,019.81 mm²`, `max_time = 2.60s`.
- `ab_in/` 8-file `train/` benchmark (`--time-limit 30 --seed 42`): `8/8` (`100%`) valid, `total_n = 145` (up from V2 `135..136` and V3 `141`, `0` regressions), `71.03%` average utilization (`total_WA = 20,859,113.14 mm²`), and average runtime reduced from `30.0s` to `23.60s` via adaptive early stopping.
