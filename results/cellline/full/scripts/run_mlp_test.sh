#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
OUT=${2:?output directory of run_mlp.sh}
shift 2
for a in "$@"; do
  case "$a" in
    --with-truth|--stage|--stage=*|--panel|--panel=*|--out|--out=*|--split|--split=*|--hgnc|--hgnc=*) echo "flag not allowed: $a" >&2; exit 2 ;;
  esac
done
source ~/CS282/scripts/common.sh
export CUDA_VISIBLE_DEVICES=$GPU
PANEL=~/CS282/data/panels/xatlas_measured_hgnc.txt
test -s "$OUT/mlp.pt"
echo "== test features $(date)"
if [ ! -s "$OUT/features_test.npz" ]; then
  python ~/CS282/scripts/mlp_features.py "${DATA[@]}" "${CAPS[@]}" "$@" --stage test --panel "$PANEL" --out "$OUT" > "$OUT/features_test.log" 2>&1
fi
echo "== predict test $(date)"
python ~/CS282/scripts/mlp_predict.py --model "$OUT/mlp.pt" --features "$OUT/features_test.npz" --out "$OUT/predictions_mlp_test.npz"
echo "== done $(date)"
