#!/usr/bin/env bash
# Backup 1-cell Kaggle Notebook runner for fabric-nest V7 (zero local PC CPU load).
# Usage in Kaggle cell:
#   PART=1 START=0 END=199 TIME_LIMIT=105 BRANCH=develop bash tools/kaggle_sharded_run.sh
set -euo pipefail

PART="${PART:-1}"
START="${START:-0}"
END="${END:-199}"
TIME_LIMIT="${TIME_LIMIT:-105}"
BRANCH="${BRANCH:-develop}"

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi

cd /tmp
rm -rf Hackathon
git clone --depth 1 -b "$BRANCH" "https://github.com/TBL251/Hackathon.git"
cd /tmp/Hackathon/fabric-nest
cargo build --release --locked

cd /tmp/Hackathon
BIN="./fabric-nest/target/release/fabric-nest"
OUT_ROOT="/tmp/results_part${PART}"
OUT_JSON="$OUT_ROOT/json"
OUT_IMG="$OUT_ROOT/images"
rm -rf "$OUT_ROOT"
mkdir -p "$OUT_JSON" "$OUT_IMG"

for i in $(seq "$START" "$END"); do
    base=$(printf "set_%06d" "$i")
    "$BIN" "train/${base}.json" "$OUT_JSON/${base}.json" --time-limit "$TIME_LIMIT" --seed 42
    python3 tools/render_svg.py "train/${base}.json" "$OUT_JSON/${base}.json" "$OUT_IMG/${base}.svg" >/dev/null
done

LOG="/kaggle/working/verify_part${PART}.log"
"$BIN" --verify-only --dir train "$OUT_JSON" | tee "$LOG"

cd /tmp
zip -q -r "/kaggle/working/results_part${PART}.zip" "results_part${PART}"
ls -lh "/kaggle/working/results_part${PART}.zip"
