#!/usr/bin/env bash
# One-time setup of the GPU environment for Experiment 2 on GPU2. Run by hand, once.
#
# In short: builds the conda env "stack-comp" from Soo's tested environment file, installs our
# three local packages without letting pip change anything else, checks that everything imports
# and the GPU is visible, runs our tests on the CPU, and saves the versions it found.
#
#     bash compositional/cluster/setup.sh          # from anywhere inside the repo
#
# Technical details:
# - Environment file: env/cs282_environment.yml, Soo's export from GPU2, unchanged (see
#   env/SOO_ENV_README.md). Python 3.13, torch 2.14.1+cu126, arc-stack 0.1.3. GPU2's driver (535)
#   supports CUDA 12.2; the CUDA 12.6 wheels run through minor-version compatibility. Never upgrade
#   torch to a CUDA 13 build.
# - LD_LIBRARY_PATH is set inside the env (Soo's README). Without it torch loads the system
#   libstdc++ and scipy fails to import, so always `conda activate` the env.
# - Our packages are installed editable with --no-deps: stack_robustness (shared scoring),
#   stack_compositional (ours) and stack_ttt (generic parts only, decision D1; no TTT arm is run).
# - Variables you can override: ENV_NAME (default stack-comp), CONDA_SH (default
#   ~/miniforge3/etc/profile.d/conda.sh).
set -euo pipefail

ENV_NAME=${ENV_NAME:-stack-comp}
CONDA_SH="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
EXPECTED_TORCH="2.14.1+cu126"

step() { echo; echo "== $*"; }

step "1/6 conda ($CONDA_SH)"
test -f "$CONDA_SH" || { echo "conda not found at $CONDA_SH; set CONDA_SH" >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONDA_SH"

step "2/6 env '$ENV_NAME' from env/cs282_environment.yml"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "env '$ENV_NAME' exists; not recreating (delete it with: conda env remove -n $ENV_NAME)"
else
  conda env create -n "$ENV_NAME" -f "$HERE/env/cs282_environment.yml"
fi
conda activate "$ENV_NAME"
conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib" >/dev/null
conda deactivate && conda activate "$ENV_NAME"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

step "3/6 our packages (editable, --no-deps: pip may not change torch or anything else)"
pip install --no-deps -e "$REPO" -e "$REPO/compositional" -e "$REPO/ttt"

step "4/6 imports, torch version, GPU"
python - "$EXPECTED_TORCH" <<'EOF'
import sys
import scipy, stack, torch
import stack_robustness, stack_compositional, stack_ttt  # noqa: F401
expected = sys.argv[1]
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPUs:", torch.cuda.device_count())
if torch.__version__ != expected:
    sys.exit(f"torch is {torch.__version__}, expected {expected}; do not upgrade torch on GPU2")
if not torch.cuda.is_available():
    print("WARNING: no GPU visible here (fine on a login node; needed for the runs)")
EOF

step "5/6 our tests on the CPU (all must pass; none skipped here, torch is installed)"
(cd "$REPO/compositional" && CUDA_VISIBLE_DEVICES="" python -m pytest -q)

step "6/6 versions -> results/compositional/cluster_versions.txt"
mkdir -p "$REPO/results/compositional"
{
  echo "# written by compositional/cluster/setup.sh on $(date -u +%Y-%m-%dT%H:%MZ), env $ENV_NAME"
  python -c "import sys; print('python', sys.version.split()[0])"
  for p in torch arc-stack scanpy anndata pandas numpy scipy scikit-learn; do
    pip show "$p" 2>/dev/null | awk -v p="$p" '/^Version:/{print p, $2}'
  done
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi: not available"
} > "$REPO/results/compositional/cluster_versions.txt"
cat "$REPO/results/compositional/cluster_versions.txt"

echo; echo "setup done. Next: bash compositional/cluster/check.sh"
