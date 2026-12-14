"""Cache every condition's average expression profile once (step 5.2).

In short: the scoring workers (step 5.3) need, for every gene and every condition, the average
expression of its cells. That covers the single genes (inputs to every method) and the training
pairs (targets for fitting `weighted` and `ridge`). Computing it means reading the 699 MB data
file, so we do it once here and save a small file that every worker reads instead.

    cd stack-robustness            # repo root
    python compositional/scripts/cache_profiles.py

Technical details:
- Same preprocessing as the contexts: `contexts.load_norman` (log1p of counts per 10k, on STACK's
  genes detected in at least 3 cells, i.e. 11,789 genes), then the shared `baselines.pseudobulk`
  over **all** cells of each condition. The contexts' additive baseline uses this same all-cell
  pseudobulk for the singles.
- Output: `data/processed/compositional/profiles_all.npz` with
  - `profiles` (conditions × genes, float64);
  - `conditions`, `genes`, `n_cells`.

  Load it with `load_profiles()`, which returns (profiles DataFrame, n_cells Series).
- Effects δ = profile − profiles.loc["control"].
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from stack_robustness.baselines import pseudobulk
from stack_compositional.contexts import load_norman

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
OUT = ROOT / "data/processed/compositional/profiles_all.npz"


def load_profiles(path=OUT):
    with np.load(path, allow_pickle=False) as z:
        conds, genes = z["conditions"].tolist(), z["genes"].tolist()
        return (pd.DataFrame(z["profiles"], index=conds, columns=genes),
                pd.Series(z["n_cells"], index=conds, name="n_cells"))


def main() -> None:
    start = time.time()
    adata = load_norman(ROOT / "data/raw/norman/NormanWeissman2019_filtered.h5ad",
                        ROOT / "data/raw/stack_vocab/basecount_1000per_15000max.pkl")
    print(f"[{time.time() - start:5.0f}s] loaded {adata.n_obs} cells x {adata.n_vars} genes", flush=True)
    cond = adata.obs["condition"]
    prof = pseudobulk(adata.X, cond, list(adata.var_names))
    n_cells = cond.value_counts().reindex(prof.index)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, profiles=prof.to_numpy(dtype=float),
                        conditions=np.array(prof.index, dtype=str), genes=np.array(prof.columns, dtype=str),
                        n_cells=n_cells.to_numpy())
    kinds = pd.Series(["control" if c == "control" else "double" if "+" in c else "single" for c in prof.index])
    print(f"[{time.time() - start:5.0f}s] wrote {OUT}: {prof.shape[0]} conditions "
          f"({kinds.value_counts().to_dict()}) x {prof.shape[1]} genes; "
          f"cells per condition min {n_cells.min()}, median {int(n_cells.median())}", flush=True)


if __name__ == "__main__":
    main()
