#!/usr/bin/env bash
set -euo pipefail
STAGE=${1:?val or test}
shift
source ~/CS282/scripts/common.sh
export CUDA_VISIBLE_DEVICES=
OUT=results/cellline/full/eval
mkdir -p "$OUT"
echo "== build eval $STAGE $(date)"
/usr/bin/time -v -o "$OUT/time_eval_$STAGE.txt" \
  python ~/CS282/scripts/eval_build.py "${DATA[@]}" "${CAPS[@]}" --stage "$STAGE" "$@" \
    --panel ~/CS282/data/panels/xatlas_measured_hgnc.txt \
    --train-features results/cellline/full/mlp/features_train.npz --out "$OUT" > "$OUT/eval_$STAGE.log" 2>&1
tail -1 "$OUT/eval_$STAGE.log"
echo "== done $(date)"
