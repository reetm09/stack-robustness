"""Exploratory, on the 21 validation doubles, after the round-2 results: does a STACK-free linear
prior over genes get the blend's gain too?

The blend q + l s + m s_add (`diagnose_shift.py`) beats the additive baseline mostly on genes outside
each pair's strongest changes (`blend_analysis.py`), where the additive shift is noisy. One reading is
that STACK pools genes that move together. A linear version of that: project the additive shift on
the top k directions (uncentred SVD) of the training singles' effects, single profile minus control,
P_k s_add. Compared with each pair left out (weights, and k from K, fitted on the other 20 pairs by
wMSE):
- linear prior: q + a s_add + b P_k s_add;
- STACK blend: q + l s + m s_add, from a round-2 run;
- STACK on top of the linear prior: q + l s + a s_add + b P_k s_add.

Single profiles are means of log-normalized expression over all of each condition's cells, as for the
additive baseline (`scripts/norman_baselines.py --validation`, whose loader and split this reuses);
the first run caches them in data/processed/norman2019_val_profiles.npz (about 2 minutes, 6 GB RAM).
Run from the repository root:

    ttt/.venv/bin/python ttt/scripts/linear_prior.py [--run "both"]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_shift import ROUND2_RUNS, shifts  # noqa: E402
from stack_robustness.baselines import pseudobulk  # noqa: E402
from stack_robustness.evaluation import EvalContext  # noqa: E402
from stack_robustness.stats import paired_summary  # noqa: E402

CACHE = ROOT / "data/processed/norman2019_val_profiles.npz"
OUT = ROOT / "results/ttt/val_v2_round2/linear_prior.md"
K = [2, 5, 10, 20, 40]
CONTROL = "control"


def profiles() -> pd.DataFrame:
    if not CACHE.exists():
        from norman_baselines import load_log_normalized
        adata = load_log_normalized(3)
        tested = pd.read_csv(ROOT / "splits/norman2019_conditions.csv")
        adata = adata[~adata.obs["condition"].isin(tested.loc[tested["split"].eq("test"), "condition"]).to_numpy()].copy()
        p = pseudobulk(adata.X, adata.obs["condition"], list(adata.var_names))
        np.savez_compressed(CACHE, values=p.to_numpy(np.float64), conditions=p.index.to_numpy(str),
                            genes=np.asarray(p.columns, dtype=str))
    z = np.load(CACHE)
    return pd.DataFrame(z["values"], index=z["conditions"], columns=z["genes"])


def lstsq(columns, targets, weights):
    """w-weighted least squares over pairs: one coefficient per column."""
    gram = sum(np.stack(c) * w @ np.stack(c).T for c, w in zip(columns, weights))
    rhs = sum(np.stack(c) * w @ t for c, t, w in zip(columns, targets, weights))
    return np.linalg.solve(gram, rhs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="both", choices=list(ROUND2_RUNS))
    args = parser.parse_args()
    ctx = EvalContext.load(ROOT / "data/processed/norman2019_val_eval.npz")
    panel = ctx.panels["stack_genes"]
    prof = profiles()[panel]
    split = pd.read_csv(ROOT / "splits/norman2019_val_conditions.csv")
    train = set(split.loc[split["split"].eq("train"), "condition"])
    singles = sorted(c for c in prof.index if c in train and "+" not in c and c != CONTROL)
    # The cached profiles must rebuild the evaluation's additive baseline exactly.
    for pair in ctx.truth.index:
        a, b = pair.split("+")
        rebuilt = prof.loc[a] + prof.loc[b] - prof.loc[CONTROL]
        assert np.allclose(rebuilt, ctx.baselines["additive"].loc[pair, panel], atol=1e-5), pair
    effects = (prof.loc[singles] - prof.loc[CONTROL]).to_numpy()
    _, _, vt = np.linalg.svd(effects, full_matrices=False)

    folder, arm = ROUND2_RUNS[args.run]
    pairs = sorted(p.stem for p in (folder / "pairs").glob("*.npz"))
    data = {p: shifts(ctx, panel, folder, arm, p) for p in pairs}
    proj = {k: {p: vt[:k].T @ (vt[:k] @ sa) for p, (_, sa, _, _) in data.items()} for k in K}
    err = {name: {} for name in ["additive", "linear prior", "STACK blend", "STACK on top of the linear prior"]}
    chosen = []
    for p, (s, sa, st, w) in data.items():
        others = [o for o in pairs if o != p]
        ws, ts = [data[o][3] for o in others], [data[o][2] for o in others]

        def fitted(cols_of):
            coef = lstsq([cols_of(o) for o in others], ts, ws)
            return coef, sum(np.sum(data[o][3] * (coef @ np.stack(cols_of(o)) - data[o][2]) ** 2) for o in others)

        k = min(K, key=lambda k: fitted(lambda o: [data[o][1], proj[k][o]])[1])
        chosen.append(k)
        lin, _ = fitted(lambda o: [data[o][1], proj[k][o]])
        stack, _ = fitted(lambda o: [data[o][0], data[o][1]])
        both, _ = fitted(lambda o: [data[o][0], data[o][1], proj[k][o]])
        err["additive"][p] = np.sum(w * (sa - st) ** 2)
        err["linear prior"][p] = np.sum(w * (lin @ np.stack([sa, proj[k][p]]) - st) ** 2)
        err["STACK blend"][p] = np.sum(w * (stack @ np.stack([s, sa]) - st) ** 2)
        err["STACK on top of the linear prior"][p] = np.sum(w * (both @ np.stack([s, sa, proj[k][p]]) - st) ** 2)
    err = {k: pd.Series(v) for k, v in err.items()}
    lines = [f"# A STACK-free linear prior against the STACK blend ({args.run}, 21 validation doubles)\n",
             "Written by `ttt/scripts/linear_prior.py`; definitions in its docstring. Exploratory and post hoc. "
             f"{len(singles)} training singles; k chosen per left-out pair from {K} (median "
             f"{int(np.median(chosen))}, range {min(chosen)} to {max(chosen)}).\n",
             "| predictor | median wMSE |", "|---|---|"]
    lines += [f"| {name} | {e.median():.5f} |" for name, e in err.items()]
    lines += ["\nB minus A per pair, so positive means A is better; bootstrap 95% interval (10,000 resamples); "
              "ties within 1% of B.\n", "| A vs B | median | 95% interval | A better / tie / B better |",
              "|---|---|---|---|"]
    for a, b in [("linear prior", "additive"), ("STACK blend", "additive"), ("STACK blend", "linear prior"),
                 ("STACK on top of the linear prior", "linear prior")]:
        d = err[b] - err[a]
        rel = d / err[b]
        s = paired_summary(d, n_boot=10000, seed=0)
        lines.append(f"| {a} vs {b} | {s['median']:+.5f} | [{s['ci_low']:+.5f}, {s['ci_high']:+.5f}] | "
                     f"{int((rel > 0.01).sum())} / {int((rel.abs() <= 0.01).sum())} / {int((rel < -0.01).sum())} |")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
