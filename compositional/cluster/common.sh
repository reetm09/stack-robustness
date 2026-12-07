# Shared settings for every Experiment 2 GPU script. Sourced, not run.
#
# In short: activates the env, moves to the repo, and defines where the model and the data live,
# so every run script uses the same files. Nothing here starts any computation.
#
# Adapted from Soo's Study 1 `common.sh` (branch Soo, results/cellline/full/scripts/common.sh,
# commit 93ce2de): the same idea (one sourced file with the env and shared path variables), with our
# own paths, comments, and no TTT code on the path.
#
# Technical details:
# - Paths are relative to the repo (found from this file's location), so the repo can be cloned
#   anywhere. Each one can be overridden by setting the variable before sourcing:
#   - STACK_CKPT: the STACK checkpoint (Study 1 uses Stack-Large-Aligned, bc_large_aligned.ckpt);
#   - STACK_VOCAB, NORMAN_H5AD;
#   - CONTEXTS: the saved grading kits;
#   - SPLITS: our split files.
# - TORCH_DISABLE_NATIVE_JIT=1: avoids Triton compiling GPU kernels on first use, which needs a C
#   compiler on the GPU node (ttt/README.md, cluster notes).
# - Activating the env (not calling its python directly) applies the env's LD_LIBRARY_PATH (Soo's
#   README).

ENV_NAME=${ENV_NAME:-stack-comp}
CONDA_SH="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
# Stop here (return 1 to the caller) if conda or the env is missing, instead of carrying on.
if [ ! -f "$CONDA_SH" ]; then echo "conda not found at $CONDA_SH (set CONDA_SH)" >&2; return 1; fi
# shellcheck disable=SC1090
source "$CONDA_SH" || return 1
conda activate "$ENV_NAME" || { echo "env '$ENV_NAME' not found (run setup.sh)" >&2; return 1; }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"

export TORCH_DISABLE_NATIVE_JIT=1
export PYTHONUNBUFFERED=1

STACK_CKPT=${STACK_CKPT:-$REPO/data/raw/stack/Stack-Large-Aligned/bc_large_aligned.ckpt}
STACK_VOCAB=${STACK_VOCAB:-$REPO/data/raw/stack_vocab/basecount_1000per_15000max.pkl}
NORMAN_H5AD=${NORMAN_H5AD:-$REPO/data/raw/norman/NormanWeissman2019_filtered.h5ad}
CONTEXTS=${CONTEXTS:-$REPO/data/processed/compositional}
SPLITS=${SPLITS:-$REPO/splits/compositional}
LOGS=${LOGS:-$REPO/results/compositional/logs}
mkdir -p "$LOGS"

# Every run script starts with `require_files`, so a missing file fails in seconds, not after
# loading data for minutes.
require_files() {
  local missing=0
  for f in "$@"; do
    if [ ! -e "$f" ]; then echo "missing: $f" >&2; missing=1; fi
  done
  return $missing
}
