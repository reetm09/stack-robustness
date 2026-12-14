#!/usr/bin/env bash
set -euo pipefail
STAGE=${1:?val or test}
shift
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=
OUT=results/cellline/full/eval
mkdir -p "$OUT"
echo "== build eval $STAGE $(date)"
/usr/bin/time -v -o "$OUT/time_eval_$STAGE.txt" \
  python "$SCRIPTS"/eval_build.py "${DATA[@]}" "${CAPS[@]}" --stage "$STAGE" "$@" \
    --panel "$PANEL" \
    --train-features results/cellline/full/mlp/features_train.npz --out "$OUT" > "$OUT/eval_$STAGE.log" 2>&1
tail -1 "$OUT/eval_$STAGE.log"
echo "== done $(date)"
