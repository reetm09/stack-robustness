#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index}
OUT=${2:?output directory}
shift 2
for a in "$@"; do
  case "$a" in
    --with-truth|--stage|--stage=*|--panel|--panel=*|--out|--out=*|--split|--split=*|--hgnc|--hgnc=*) echo "flag not allowed: $a" >&2; exit 2 ;;
  esac
done
source ~/CS282/scripts/common.sh
export CUDA_VISIBLE_DEVICES=$GPU
PANEL=~/CS282/data/panels/xatlas_measured_hgnc.txt
if compgen -G "$OUT/features_*.npz" > /dev/null || [ -e "$OUT/mlp.pt" ]; then echo "output directory already has results: $OUT" >&2; exit 2; fi
mkdir -p "$OUT"
features() {
  local stage=$1
  shift
  python ~/CS282/scripts/mlp_features.py "${DATA[@]}" "${CAPS[@]}" "$@" --stage "$stage" --with-truth --panel "$PANEL" --out "$OUT" > "$OUT/features_$stage.log" 2>&1
}
echo "== features $(date)"
features train "$@" & p_train=$!
features val "$@" & p_val=$!
fail=0
wait "$p_train" || { echo "train features failed, see $OUT/features_train.log" >&2; fail=1; }
wait "$p_val" || { echo "val features failed, see $OUT/features_val.log" >&2; fail=1; }
[ "$fail" -eq 0 ]
echo "== train mlp $(date)"
python ~/CS282/scripts/mlp_train.py --features "$OUT" --out "$OUT" > "$OUT/mlp_train.log" 2>&1
tail -1 "$OUT/mlp_train.log"
echo "== done $(date)"
