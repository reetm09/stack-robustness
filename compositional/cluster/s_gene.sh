#!/usr/bin/env bash
# Fine-tuned STACK on S-gene (step 8): mini run, validation sweep, and the final test runs.
#
# In short: three modes, each on one GPU, inside tmux.
#
#     bash compositional/cluster/s_gene.sh mini  <gpu>                    # 20 steps, 3 val pairs, seed 0: a check
#     bash compositional/cluster/s_gene.sh sweep <gpu> "<seeds>"          # e.g. "0 1": both scopes per seed
#     SCOPE=final_block STOP_AT=1000 \
#       bash compositional/cluster/s_gene.sh final <gpu> "<seeds>"        # only after PROTOCOL.md is frozen
#     ... add --dry-run as the last argument to print the commands only.
#
# Spread the sweep over free GPUs, one tmux window each, e.g.:
#     s_gene.sh sweep 4 "0 1"   |   s_gene.sh sweep 5 "2 3"   |   s_gene.sh sweep 7 "4"
#
# Technical details:
# - Runs compositional/scripts/finetune_run.py (see its docstring); recipe in STEP8_PLAN.md / PROTOCOL.md.
# - Environment variables:
#   - SCOPES (sweep; default "final_block all_cross_cell"); SCOPE and STOP_AT (final; required);
#   - STEPS (default 2000, the schedule length), VAL_EVERY (default 500);
#   - WANDB (default 1: log to Weights & Biases; 0 to turn off; WANDB_MODE=offline also works);
#     WANDB_ENTITY (wandb reads it itself) to log to a team instead of your own account.
# - Logs are line-buffered (grep --line-buffered), so `tail -f` on the log shows progress live.
# - A sweep or final run whose run.json already exists is skipped, so a stopped sweep can be
#   restarted with the same command; an unfinished run's leftover files are cleared first.
#   Delete a finished run's folder to redo it. The mini run always reruns.
# - Outputs: results/compositional/stack/finetune/{mini,sweep/<split>_<scope>,final/<split>_<scope>_stop<N>}/.
#   Logs: results/compositional/logs/finetune_<mode>_<split>_<scope>.log.
set -euo pipefail
MODE=${1:?usage: s_gene.sh mini|sweep|final <gpu> ["<seeds>"] [--dry-run]}
GPU=${2:?usage: s_gene.sh mini|sweep|final <gpu> ["<seeds>"] [--dry-run]}
DRY=""
SEEDS="0"
for arg in "${@:3}"; do
  if [ "$arg" = "--dry-run" ]; then DRY=1; else SEEDS=$arg; fi
done
# shellcheck disable=SC1091
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
STEPS=${STEPS:-2000}
VAL_EVERY=${VAL_EVERY:-500}
WANDB=${WANDB:-1}
COMMON=(--checkpoint "$STACK_CKPT" --vocab "$STACK_VOCAB" --raw "$NORMAN_H5AD")
[ "$WANDB" = "1" ] && COMMON+=(--wandb)
BASE=results/compositional/stack/finetune

run() {  # run <log name> <out dir> <finetune_run.py args...>
  local name=$1 out=$2; shift 2
  local cmd=(python compositional/scripts/finetune_run.py "$@" "${COMMON[@]}" --out "$out")
  if [ -n "$DRY" ]; then echo "CUDA_VISIBLE_DEVICES=$GPU ${cmd[*]}"; return; fi
  if [ "$MODE" != "mini" ] && [ -f "$out/run.json" ]; then echo "== skip $name (done: $out/run.json)"; return; fi
  mkdir -p "$out"
  rm -f "$out"/val_scores.csv "$out"/val_curve.jsonl "$out"/adapter_step*.pt  # leftovers of a stopped run
  echo "== $name start $(date) on GPU $GPU"
  /usr/bin/time -v -o "$out/time.txt" "${cmd[@]}" 2>&1 | grep --line-buffered -v -E "UserWarning|ad.concat|organism' column" \
    | tee "$LOGS/finetune_$name.log"
  echo "== $name done $(date)"
}

[ -n "$DRY" ] || require_files "$STACK_CKPT" "$STACK_VOCAB" "$NORMAN_H5AD"
case "$MODE" in
  mini)
    [ -n "$DRY" ] || require_files "$CONTEXTS/s_gene_seed0_val_halves.npz"
    run mini_s_gene_seed0_val_final_block "$BASE/mini" sweep --split s_gene_seed0_val --scope final_block \
      --steps 20 --val-every 10 --limit 3 --log-every 1 --wandb-group mini
    ;;
  sweep)
    for seed in $SEEDS; do
      split=s_gene_seed${seed}_val
      [ -n "$DRY" ] || require_files "$CONTEXTS/${split}_halves.npz"
      for scope in ${SCOPES:-final_block all_cross_cell}; do
        run "sweep_${split}_${scope}" "$BASE/sweep/${split}_${scope}" sweep --split "$split" --scope "$scope" \
          --steps "$STEPS" --val-every "$VAL_EVERY"
      done
    done
    ;;
  final)
    : "${SCOPE:?final needs SCOPE=<chosen scope> (PROTOCOL.md)}" "${STOP_AT:?final needs STOP_AT=<chosen step> (PROTOCOL.md)}"
    for seed in $SEEDS; do
      split=s_gene_seed${seed}
      [ -n "$DRY" ] || require_files "$CONTEXTS/${split}_halves.npz" "$CONTEXTS/${split}_all.npz"
      run "final_${split}_${SCOPE}" "$BASE/final/${split}_${SCOPE}_stop${STOP_AT}" final --split "$split" \
        --scope "$SCOPE" --steps "$STEPS" --stop-at "$STOP_AT"
    done
    ;;
  *) echo "unknown mode $MODE (mini, sweep or final)" >&2; exit 1 ;;
esac
