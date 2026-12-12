#!/usr/bin/env python3
"""Batch benchmark & 4-machine shard runner for fabric-nest."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def parse_shard(spec: str):
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid --shard '{spec}', expected k/m (e.g. 1/4)")
    k, m = int(parts[0]), int(parts[1])
    if not (1 <= k <= m):
        raise ValueError(f"invalid --shard '{spec}': require 1 <= k <= m")
    return k, m


def resolve_default_bin(root: Path) -> Path:
    exe_name = "fabric-nest.exe" if os.name == "nt" else "fabric-nest"
    local_bin = root / "fabric-nest" / "target" / "release" / exe_name
    if local_bin.exists():
        return local_bin
    on_path = shutil.which("fabric-nest")
    if on_path:
        return Path(on_path)
    return local_bin


def main():
    root = Path(__file__).resolve().parent.parent
    default_bin = resolve_default_bin(root)

    ap = argparse.ArgumentParser(description="Run fabric-nest benchmark across JSON test files")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=default_bin)
    ap.add_argument("--time-limit", type=float, default=105.0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=str, default=None, help="1-indexed shard k/m, e.g. 1/4")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    if not args.bin.exists():
        print(f"Binary not found: {args.bin}", file=sys.stderr)
        sys.exit(1)

    files = sorted(args.input_dir.glob("*.json"))
    if args.shard:
        k, m = parse_shard(args.shard)
        files = [f for idx, f in enumerate(files) if (idx % m) == (k - 1)]
    if args.limit is not None:
        files = files[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total_n = 0
    total_wa = 0.0
    valid_cnt = 0
    t_total = 0.0
    max_t = 0.0

    for idx, in_file in enumerate(files, 1):
        out_file = args.out_dir / in_file.name
        cmd = [
            str(args.bin),
            "--time-limit",
            str(args.time_limit),
            "--seed",
            str(args.seed),
        ]
        if args.threads is not None:
            cmd += ["--threads", str(args.threads)]
        cmd += [str(in_file), str(out_file)]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0

        v_proc = subprocess.run(
            [str(args.bin), "--verify-only", str(in_file), str(out_file)],
            capture_output=True,
            text=True,
        )
        valid = proc.returncode == 0 and v_proc.returncode == 0
        n_val = 0
        wa_val = 9_000_000.0
        util_val = 0.0

        if v_proc.returncode == 0 and "VALID" in v_proc.stdout:
            # VALID <path> | n=X | WA=Y | util=Z
            for tok in v_proc.stdout.strip().split("|"):
                tok = tok.strip()
                if tok.startswith("n="):
                    n_val = int(tok[2:])
                elif tok.startswith("WA="):
                    wa_val = float(tok[3:])
                elif tok.startswith("util="):
                    util_val = float(tok[5:])

        if valid:
            valid_cnt += 1
        total_n += n_val
        total_wa += wa_val
        t_total += elapsed
        max_t = max(max_t, elapsed)

        rows.append({
            "file": in_file.name,
            "valid": valid,
            "n": n_val,
            "waste_area": f"{wa_val:.2f}",
            "utilization": f"{util_val:.4f}",
            "elapsed_sec": f"{elapsed:.3f}",
        })
        status = "OK" if valid else "FAIL"
        print(
            f"[{idx}/{len(files)}] {in_file.name}: {status} | n={n_val} | WA={wa_val:.2f} | "
            f"util={util_val*100:.2f}% | {elapsed:.2f}s",
            flush=True,
        )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(
                fp, fieldnames=["file", "valid", "n", "waste_area", "utilization", "elapsed_sec"]
            )
            writer.writeheader()
            writer.writerows(rows)

    cnt = max(len(files), 1)
    print(
        f"\nSUMMARY ({len(files)} files): valid={valid_cnt}/{len(files)} | total_n={total_n} | "
        f"total_WA={total_wa:.2f} | avg_time={t_total/cnt:.2f}s | max_time={max_t:.2f}s"
    )
    sys.exit(0 if valid_cnt == len(files) else 1)


if __name__ == "__main__":
    main()
