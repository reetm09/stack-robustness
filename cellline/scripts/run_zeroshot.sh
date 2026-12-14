#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
OUT=results/cellline/full/zeroshot
mkdir -p "$OUT"
echo "== start $(date)"
/usr/bin/time -v -o "$OUT/time_predict_val.txt" \
  python -m stack_cellline.predict --stage val --arm frozen "${DATA[@]}" "${CAPS[@]}" \
    --out "$OUT/predict_val" 2>&1 | tee "$OUT/predict_val.log"
echo "== done $(date)"
