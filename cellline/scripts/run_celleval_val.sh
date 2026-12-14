#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
NAME=${2:?frozen, lora_10k or lora_40k}
CE=${CELLEVAL_DIR:?set CELLEVAL_DIR to a large disk}/val
LORA=results/cellline/full/lora_40k
case "$NAME" in
  frozen) ADAPTER=(); REAL=(--write-real) ;;
  lora_10k) ADAPTER=(--adapter "$LORA/adapter_best.pt"); REAL=() ;;
  lora_40k) ADAPTER=(--adapter "$LORA/adapter.pt"); REAL=() ;;
  *) echo "unknown model $NAME" >&2; exit 2 ;;
esac
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$CE"
echo "== generate $NAME $(date)"
python "$SCRIPTS"/gen_cells.py "${DATA[@]}" "${CAPS[@]}" --stage val --name "$NAME" "${ADAPTER[@]}" "${REAL[@]}" \
  --panel "$PANEL" --out "$CE" > "$CE/gen_$NAME.log" 2>&1
until [ -s "$CE/real_val.h5ad" ]; do
  if [ "$NAME" = frozen ]; then echo "real_val.h5ad missing" >&2; exit 1; fi
  sleep 60
done
echo "== cell-eval $NAME $(date)"
CE_PY=${CELLEVAL_PY:?set CELLEVAL_PY to the python of the cell-eval environment}
"$CE_PY" "$SCRIPTS"/celleval_run.py --pred "$CE/pred_${NAME}_val.h5ad" --real "$CE/real_val.h5ad" \
  --out "$CE/celleval_$NAME" --threads 16 > "$CE/celleval_$NAME.log" 2>&1
tail -1 "$CE/celleval_$NAME.log" | cut -c1-200
echo "== done $(date)"
