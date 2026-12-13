#!/usr/bin/env python3
"""
Targeted Cohort Optimizer with Strict Monotonic Verifier Guard for fabric-nest.

Classifies sub-80% sets from an existing solution directory (`--baseline-dir`) into
prioritized cohorts:
  - C1: 78% <= util < 80% (and n+1 <= 87.5% feasible)
  - C2: Remaining < 80% with right-tail slack (tail_set_equiv >= 0.65)
  - C3: Low-n multi-type sets (n <= 9, num_types >= 12)
  - C4: Deep-search sets needing >= +2 sets to cross 80% (multi-seed, time-capped)
  - C5: Remaining < 80% (W=1500 width-mismatch & intra-lattice concave voids)
  - QWALL: Quantization-wall sets in 78–<80% where n+1 > 87.5%

Runs the compiled `fabric-nest` solver on targeted cohorts, verifies every candidate
with `--verify-only`, and ONLY accepts a new solution into `--out-dir` if it is
100% valid AND strictly improves `n` (or reduces `WA` at equal `n`), guaranteeing
zero regression on any set already >= 80%.
"""

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path


def polygon_area(verts):
    n = len(verts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def inspect_problem_and_solution(prob_path: Path, sol_path: Path):
    with open(prob_path, "r", encoding="utf-8") as f:
        prob = json.load(f)
    L = float(prob["L"])
    W = float(prob["W"])
    sheet_area = L * W

    set_area = 0.0
    piece_radius = {}
    for p in prob["pieces"]:
        pid = p["id"]
        qty = int(p["quantity"])
        if "radius" in p and p["radius"] is not None:
            r = float(p["radius"])
            piece_radius[pid] = r
            area = math.pi * r * r
        else:
            area = polygon_area(p["vertices"])
        set_area += area * qty

    if not sol_path.exists():
        return {
            "n": 0,
            "util": 0.0,
            "wa": sheet_area,
            "set_area": set_area,
            "sheet_area": sheet_area,
            "num_types": len(prob["pieces"]),
            "next_util": set_area / sheet_area * 100.0 if sheet_area > 0 else 100.0,
            "tail_set_equiv": sheet_area / set_area if set_area > 0 else 0.0,
        }

    with open(sol_path, "r", encoding="utf-8") as f:
        sol = json.load(f)
    placements = sol.get("placements", [])
    n = len({int(pl["set_id"]) for pl in placements}) if placements else 0
    used_area = n * set_area
    util = (used_area / sheet_area) * 100.0 if sheet_area > 0 else 0.0
    wa = max(0.0, sheet_area - used_area)
    next_util = ((n + 1) * set_area / sheet_area) * 100.0 if sheet_area > 0 else 100.0

    max_x = 0.0
    for pl in placements:
        if "vertices" in pl and pl["vertices"] is not None:
            for vx, _ in pl["vertices"]:
                if vx > max_x:
                    max_x = vx
        elif "center" in pl and pl["center"] is not None:
            cx = float(pl["center"][0])
            r = piece_radius.get(pl["piece_id"], 0.0)
            if cx + r > max_x:
                max_x = cx + r

    tail_mm = max(0.0, L - max_x)
    tail_set_equiv = (tail_mm * W) / set_area if set_area > 0 else 0.0
    return {
        "n": n,
        "util": util,
        "wa": wa,
        "set_area": set_area,
        "sheet_area": sheet_area,
        "num_types": len(prob["pieces"]),
        "next_util": next_util,
        "tail_set_equiv": tail_set_equiv,
    }


def classify_cohort(meta: dict) -> str:
    if meta["util"] >= 80.0:
        return "GE80"
    if meta["next_util"] < 80.0:
        return "C4"
    if meta["n"] <= 9 and meta["num_types"] >= 12:
        return "C3"
    if 78.0 <= meta["util"] < 80.0:
        return "QWALL" if meta["next_util"] > 87.5 else "C1"
    if meta["tail_set_equiv"] >= 0.65:
        return "C2"
    return "C5"


def parse_shard(shard_str: str):
    k_str, n_str = shard_str.split("/")
    k, n = int(k_str), int(n_str)
    if k < 1 or k > n:
        raise ValueError(f"Invalid shard {shard_str}")
    return k, n


def main():
    ap = argparse.ArgumentParser(description="Monotonic targeted optimizer for sub-80% fabric-nest sets")
    ap.add_argument("--bin", default=r"fabric-nest\target\release\fabric-nest.exe", help="Path to fabric-nest executable")
    ap.add_argument("--input-dir", default="train", help="Problem JSON directory")
    ap.add_argument("--baseline-dir", required=True, help="Existing JSON solutions directory")
    ap.add_argument("--out-dir", required=True, help="Output directory (baseline copied monotonically + upgrades)")
    ap.add_argument("--cohort", default="C1,C2,C3,C4,C5", help="Comma-separated cohorts (C1,C2,C3,C4,C5,QWALL,ALL)")
    ap.add_argument("--time-limit", type=float, default=45.0, help="Per-run solver time limit (seconds)")
    ap.add_argument("--threads", type=int, default=0, help="Worker threads (0 = all)")
    ap.add_argument("--seeds", default="42", help="Comma-separated seeds (e.g. 42,1337,2026 for C4)")
    ap.add_argument("--shard", default=None, help="Shard k/N over selected targets")
    ap.add_argument("--limit", type=int, default=0, help="Max number of sets to run (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="Only classify and print target counts without solving")
    args = ap.parse_args()

    bin_path = Path(args.bin)
    in_dir = Path(args.input_dir)
    base_dir = Path(args.baseline_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_cand"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(c.strip().upper() for c in args.cohort.split(",") if c.strip())
    if "ALL" in wanted:
        wanted = {"C1", "C2", "C3", "C4", "C5", "QWALL"}

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    prob_files = sorted(in_dir.glob("*.json"))

    cohort_counts = {}
    targets = []
    for pf in prob_files:
        bf = base_dir / pf.name
        of = out_dir / pf.name
        if bf.exists() and not of.exists():
            shutil.copy2(bf, of)
        ref_sol = of if of.exists() else bf
        meta = inspect_problem_and_solution(pf, ref_sol)
        coh = classify_cohort(meta)
        cohort_counts[coh] = cohort_counts.get(coh, 0) + 1
        if coh in wanted:
            targets.append((coh, pf, of, meta))

    prio_order = {"C1": 0, "C2": 1, "C3": 2, "C5": 3, "C4": 4, "QWALL": 5}
    targets.sort(key=lambda x: (prio_order.get(x[0], 9), -x[3]["util"]))

    if args.shard:
        k, n_sh = parse_shard(args.shard)
        targets = [t for idx, t in enumerate(targets) if (idx % n_sh) == (k - 1)]
    if args.limit > 0:
        targets = targets[: args.limit]

    print("Cohort breakdown:", dict(sorted(cohort_counts.items())))
    print(f"Selected targets ({sorted(wanted)}): {len(targets)} sets | seeds={seeds} | time_limit={args.time_limit}s")
    if args.dry_run:
        return

    upgraded = 0
    crossed_80 = 0
    net_delta_n = 0

    for idx, (coh, pf, of, old_meta) in enumerate(targets, 1):
        best_n = old_meta["n"]
        best_wa = old_meta["wa"]
        best_cand = None
        run_seeds = seeds if coh == "C4" else [seeds[0]]

        for sd in run_seeds:
            cand_path = tmp_dir / f"{pf.stem}_s{sd}.json"
            cmd = [
                str(bin_path),
                str(pf),
                str(cand_path),
                "--time-limit",
                str(args.time_limit),
                "--seed",
                str(sd),
            ]
            if args.threads > 0:
                cmd += ["--threads", str(args.threads)]
            t0 = time.time()
            subprocess.run(cmd, capture_output=True, text=True)
            dt = time.time() - t0
            ver = subprocess.run(
                [str(bin_path), "--verify-only", str(pf), str(cand_path)],
                capture_output=True,
                text=True,
            )
            if ver.returncode != 0:
                continue
            new_meta = inspect_problem_and_solution(pf, cand_path)
            if new_meta["n"] > best_n or (
                new_meta["n"] == best_n and new_meta["wa"] + 0.01 < best_wa
            ):
                best_n = new_meta["n"]
                best_wa = new_meta["wa"]
                best_cand = (cand_path, new_meta, dt, sd)

        if best_cand is not None:
            cand_path, new_meta, dt, sd = best_cand
            shutil.copy2(cand_path, of)
            dn = new_meta["n"] - old_meta["n"]
            if dn > 0:
                upgraded += 1
                net_delta_n += dn
                if old_meta["util"] < 80.0 and new_meta["util"] >= 80.0:
                    crossed_80 += 1
            print(
                f"[{idx}/{len(targets)}] {coh:5s} {pf.name} | "
                f"n: {old_meta['n']} ({old_meta['util']:.2f}%) -> {new_meta['n']} ({new_meta['util']:.2f}%) "
                f"[+{dn}, seed={sd}, {dt:.1f}s]",
                flush=True,
            )
        else:
            print(
                f"[{idx}/{len(targets)}] {coh:5s} {pf.name} | KEPT {old_meta['n']} ({old_meta['util']:.2f}%)",
                flush=True,
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nDone: Upgraded={upgraded}/{len(targets)} sets (+{net_delta_n} sets total), Newly >=80%={crossed_80}")


if __name__ == "__main__":
    main()
