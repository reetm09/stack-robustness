#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=results/cellline/full/plan_check
mkdir -p "$OUT"
python -m stack_cellline.run "${DATA[@]}" "${CAPS[@]}" --val-genes 200 --plan-only --out "$OUT/train" > "$OUT/train.log" 2>&1
grep "\[cellline\] plan" "$OUT/train.log" || true
python -m stack_cellline.predict --stage val --arm frozen "${DATA[@]}" "${CAPS[@]}" --plan-only --out "$OUT/predict_val" > "$OUT/predict_val.log" 2>&1
grep "\[cellline\] stage plan" "$OUT/predict_val.log" || true
