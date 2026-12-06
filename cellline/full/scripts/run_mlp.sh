#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
OUT=${2:-results/cellline/full/mlp}
shift 2 || true
source ~/CS282/scripts/common.sh
export CUDA_VISIBLE_DEVICES=$GPU
PANEL=~/CS282/data/panels/xatlas_measured_hgnc.txt
mkdir -p "$OUT"
echo "== features $(date)"
python ~/CS282/scripts/mlp_features.py "${DATA[@]}" "${CAPS[@]}" "$@" --stage train --with-truth --panel "$PANEL" --out "$OUT" 2>&1 | grep -v "UserWarning\|warnings.warn\|utils.warn_names_duplicates" | tee "$OUT/features_train.log" &
python ~/CS282/scripts/mlp_features.py "${DATA[@]}" "${CAPS[@]}" "$@" --stage val --with-truth --panel "$PANEL" --out "$OUT" 2>&1 | grep -v "UserWarning\|warnings.warn\|utils.warn_names_duplicates" | tee "$OUT/features_val.log" &
python ~/CS282/scripts/mlp_features.py "${DATA[@]}" "${CAPS[@]}" "$@" --stage test --panel "$PANEL" --out "$OUT" 2>&1 | grep -v "UserWarning\|warnings.warn\|utils.warn_names_duplicates" | tee "$OUT/features_test.log" &
wait
for s in train val test; do test -s "$OUT/features_$s.npz"; done
echo "== train mlp $(date)"
python ~/CS282/scripts/mlp_train.py --features "$OUT" --out "$OUT" 2>&1 | tee "$OUT/mlp_train.log"
echo "== done $(date)"
