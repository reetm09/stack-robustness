#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
LORA=results/cellline/full/lora_40k
OUT=results/cellline/full/test_predictions
for f in "$LORA/adapter_best.pt" "$LORA/adapter.pt"; do test -s "$f"; done
mkdir -p "$OUT"
echo "== predict test $(date)"
/usr/bin/time -v -o "$OUT/time_predict_test.txt" \
  python -m stack_cellline.predict --stage test \
    --arm frozen lora_10k="$LORA/adapter_best.pt" lora_40k="$LORA/adapter.pt" "${DATA[@]}" "${CAPS[@]}" \
    --out "$OUT" 2>&1 | tee "$OUT/predict_test.log"
echo "== done $(date)"
