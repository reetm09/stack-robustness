#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
OUT=results/cellline/full/lora_40k
mkdir -p "$OUT"
echo "== train $(date)"
/usr/bin/time -v -o "$OUT/time_train.txt" \
  python -m stack_cellline.run "${DATA[@]}" "${CAPS[@]}" --val-genes 200 \
    --steps 40000 --val-every 2000 \
    --scope all_cross_cell --lr 3e-4 --reveal prompt --freeze-cls \
    --out "$OUT" 2>&1 | tee "$OUT/train.log"
echo "== predict val $(date)"
/usr/bin/time -v -o "$OUT/time_predict_val.txt" \
  python -m stack_cellline.predict --stage val \
    --arm best="$OUT/adapter_best.pt" last="$OUT/adapter.pt" "${DATA[@]}" "${CAPS[@]}" \
    --out "$OUT/predict_val" 2>&1 | tee "$OUT/predict_val.log"
echo "== done $(date)"
