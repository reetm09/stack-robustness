#!/usr/bin/env bash
set -euo pipefail
source ~/CS282/scripts/common.sh
OUT=results/cellline/full/plan_check
mkdir -p "$OUT"
python -m stack_cellline.run "${DATA[@]}" "${CAPS[@]}" --val-genes 200 --plan-only --out "$OUT/train" 2>&1 | grep -v UserWarning | tail -5
python -m stack_cellline.predict --stage val --arm frozen "${DATA[@]}" "${CAPS[@]}" --plan-only --out "$OUT/predict_val" 2>&1 | grep -v UserWarning | tail -5
