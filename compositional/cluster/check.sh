#!/usr/bin/env bash
# Pre-flight check before any GPU run: is everything in place? Uses no GPU and reads no data.
#
# In short: like Soo's plan_check.sh, this lists what each stage needs and whether it is there,
# so problems show up before a GPU is used.
#
#     bash compositional/cluster/check.sh
#
# Technical details:
# - Checks:
#   - the env, the packages and the torch version;
#   - the STACK checkpoint, the vocab and the Norman data;
#   - the 24 saved contexts and the split files;
#   - which run scripts exist yet (stack_run.py arrives in step 6).
# - Exits 1 if anything needed for the next stage is missing.
# - Override any path as in common.sh, e.g. `STACK_CKPT=/path/to/ckpt bash .../check.sh`.
set -uo pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/common.sh" || { echo "check FAILED: environment not ready (see above)" >&2; exit 1; }
CONDA_SH="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"

ok=0
say() { printf '%-8s %s\n' "$1" "$2"; }
need() { if [ -e "$2" ]; then say ok "$1: $2"; else say MISSING "$1: $2"; ok=1; fi; }

echo "== environment"
python - <<'EOF' || ok=1
import torch, stack, stack_robustness, stack_compositional, stack_ttt  # noqa: F401
print(f"ok       torch {torch.__version__}, GPUs visible: {torch.cuda.device_count()}")
EOF

echo "== model and raw data"
need "STACK checkpoint" "$STACK_CKPT"
need "STACK vocab" "$STACK_VOCAB"
need "Norman data" "$NORMAN_H5AD"

echo "== contexts (24 expected) and splits"
n=$(ls "$CONTEXTS"/*_halves.npz "$CONTEXTS"/*_all.npz 2>/dev/null | grep -v '/profiles_all.npz$' | wc -l | tr -d ' ')
if [ "$n" -ge 24 ]; then say ok "$n contexts in $CONTEXTS"; else say MISSING "$n of 24 contexts in $CONTEXTS"; ok=1; fi
need "profile cache" "$CONTEXTS/profiles_all.npz"
need "S-all split" "$SPLITS/s_all_conditions.csv"
for k in 0 1 2 3 4; do need "S-gene seed $k" "$SPLITS/s_gene_seed${k}_conditions.csv"; done

echo "== GPU stages"
if [ -e "$REPO/compositional/scripts/stack_run.py" ]; then
  say ok "stack_run.py present"
else
  say later "stack_run.py not written yet (step 6); runs cannot start"
fi

echo
if [ "$ok" -eq 0 ]; then echo "check passed"; else echo "check FAILED: fix the MISSING lines above"; fi
exit $ok
