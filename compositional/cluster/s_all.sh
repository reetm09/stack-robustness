#!/usr/bin/env bash
# Frozen STACK on S-all (all 131 pairs, both orders) and on S-shared (26 pairs, for comparison
# with Study 4), plus single-gene predictions and embeddings (steps 6-7). Run after smoke.sh passes.
#
# In short: the full frozen-STACK run for Q1-Q3, on one GPU, inside tmux.
#
#     bash compositional/cluster/s_all.sh <gpu>
#     bash compositional/cluster/s_all.sh <gpu> --dry-run
#
# Technical details:
# - S-all: --singles (STACK's own single-gene effects for the `weighted` arm) and --embeddings
#   (control-subtracted, decision D4). They are computed once here and reused for every split.
# - S-shared: pairs only (its singles and embeddings are the same cells as S-all's).
# - Outputs: results/compositional/stack/{s_all,s_shared}/ (frozen.npz, run.json, scores.csv,
#   time.txt). Logs: results/compositional/logs/stack_{s_all,s_shared}.log.
set -euo pipefail
GPU=${1:?usage: s_all.sh <gpu index> [--dry-run]}
DRY=${2:-}
# shellcheck disable=SC1091
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
COMMON=(--checkpoint "$STACK_CKPT" --vocab "$STACK_VOCAB" --raw "$NORMAN_H5AD" --score)
RUNS=("s_all --singles --embeddings" "s_shared")
for run in "${RUNS[@]}"; do
  read -r split extra <<< "$run"
  out=results/compositional/stack/$split
  # shellcheck disable=SC2206
  cmd=(python compositional/scripts/stack_run.py --split "$split" $extra "${COMMON[@]}" --out "$out")
  if [ "$DRY" = "--dry-run" ]; then echo "CUDA_VISIBLE_DEVICES=$GPU ${cmd[*]}"; continue; fi
  require_files "$STACK_CKPT" "$STACK_VOCAB" "$NORMAN_H5AD" "$CONTEXTS/${split}_halves.npz"
  mkdir -p "$out"
  echo "== $split start $(date) on GPU $GPU"
  /usr/bin/time -v -o "$out/time.txt" "${cmd[@]}" 2>&1 | grep --line-buffered -v -E "UserWarning|ad.concat|organism. column" | tee "$LOGS/stack_$split.log"
  echo "== $split done $(date)"
done
