#!/usr/bin/env bash
# Smoke test (step 6): frozen STACK on the first 3 S-all pairs, both orders, then a quick score.
#
# In short: a few minutes on one GPU, to prove that the model loads, generation works and the
# numbers look sane before the full runs.
#
#     bash compositional/cluster/smoke.sh <gpu>              # e.g. 3; pick a free one with nvidia-smi
#     bash compositional/cluster/smoke.sh <gpu> --dry-run    # print the command only
#
# Technical details: the pattern follows Soo's run_zeroshot.sh (GPU number as the argument,
# CUDA_VISIBLE_DEVICES, tee to a log, /usr/bin/time -v for time and peak memory).
# Outputs go to results/compositional/stack/smoke/.
set -euo pipefail
GPU=${1:?usage: smoke.sh <gpu index> [--dry-run]}
DRY=${2:-}
# shellcheck disable=SC1091
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
OUT=results/compositional/stack/smoke
CMD=(python compositional/scripts/stack_run.py --split s_all --limit 3 --score
     --checkpoint "$STACK_CKPT" --vocab "$STACK_VOCAB" --raw "$NORMAN_H5AD" --out "$OUT")
if [ "$DRY" = "--dry-run" ]; then echo "CUDA_VISIBLE_DEVICES=$GPU ${CMD[*]}"; exit 0; fi
require_files "$STACK_CKPT" "$STACK_VOCAB" "$NORMAN_H5AD" "$CONTEXTS/s_all_halves.npz"
mkdir -p "$OUT"
echo "== smoke start $(date) on GPU $GPU"
/usr/bin/time -v -o "$OUT/time.txt" "${CMD[@]}" 2>&1 | grep --line-buffered -v -E "UserWarning|ad.concat|organism. column" | tee "$LOGS/stack_smoke.log"
echo "== smoke done $(date)"
