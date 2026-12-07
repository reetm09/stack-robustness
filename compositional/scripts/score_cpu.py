"""Fit and score the non-STACK methods on every split, in parallel (steps 5.3 and 5.4).

In short: for each split, this fits the simple methods on that split's training pairs only,
predicts the held-out pairs, and grades the predictions in both scoring modes. The grades are added
to the split's `scores.csv`. For S-all and S-shared it also writes `behavior.csv`: how much of each
gene's single effect is in the real pair and in the simple references (Q2). Each split runs in its
own process, 8 at a time.

    cd stack-robustness            # repo root
    python compositional/scripts/score_cpu.py                       # all 12 splits, 8 workers
    python compositional/scripts/score_cpu.py --splits s_shared --workers 1

Technical details:
- Needs `data/processed/compositional/profiles_all.npz` (`cache_profiles.py`) and each split's
  contexts `<split>_{halves,all}.npz` (`build_contexts.py`).
- Methods: see `stack_compositional.cpu_baselines.predict_split`.
- `scores.csv` is rewritten, not appended blindly:
  - the reference rows from `build_contexts.py` are kept;
  - rows for the models produced here, and all `residual_pearson` rows, are replaced.

  So re-running gives the same file.
- `residual_pearson` (top-100 DE genes) is computed for the baselines and the new models.
- `behavior.csv`:
  - halves-mode truth; top-200 DE-vs-rest genes on HVG; both orders;
  - models: truth, prompt_only, query_only, additive;
  - plus the pair's additivity group.
- `fit_info.json` per split: chosen weights / λ, the number of training pairs, and the run time.
- Each worker is limited to 1 BLAS/OpenMP thread, so 8 workers don't fight over the 10 cores.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # before numpy is imported, here and in every worker

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
PROC = ROOT / "data/processed/compositional"
RESULTS = ROOT / "results/compositional"
SPLITS = {"s_shared": ("splits/norman2019_conditions.csv", None),
          "s_all": ("splits/compositional/s_all_conditions.csv", "splits/compositional/s_all_folds.csv")}
for _k in range(5):
    SPLITS[f"s_gene_seed{_k}"] = (f"splits/compositional/s_gene_seed{_k}_conditions.csv", None)
    SPLITS[f"s_gene_seed{_k}_val"] = (f"splits/compositional/s_gene_seed{_k}_val_conditions.csv", None)
BEHAVIOR_SPLITS = ("s_all", "s_shared")


def load_effects() -> pd.DataFrame:
    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        prof = pd.DataFrame(z["profiles"], index=z["conditions"].tolist(), columns=z["genes"].tolist())
    return prof.sub(prof.loc["control"], axis=1)


def behavior_rows(ctx, effects: pd.DataFrame) -> pd.DataFrame:
    from stack_compositional.behavior import behavior_table, both_orders, top_de_genes
    from stack_compositional.combine import additive, flip, prompt_only, query_only
    from stack_compositional.report import load_groups

    held = list(ctx.truth.index)
    genes = top_de_genes(ctx, "hvg2000", 200)
    truth = ctx.truth.sub(ctx.ctrl, axis=1)
    singles = effects.loc[[c for c in effects.index if "+" not in c and c != "control"]]
    orders = both_orders(held)
    truth_both = pd.concat([truth, truth.rename(index=flip)]).loc[orders]
    models = {"truth": truth_both, "prompt_only": prompt_only(singles, orders),
              "query_only": query_only(singles, orders), "additive": additive(singles, orders)}
    groups = load_groups()
    out = []
    for name, pred in models.items():
        t = behavior_table(pred, singles, genes, truth=truth).assign(model=name)
        t["canonical"] = [p if p in truth.index else flip(p) for p in t["pair"]]
        out.append(t)
    out = pd.concat(out, ignore_index=True)
    out["group"] = out["canonical"].map(groups)
    return out[["model", "pair", "canonical", "prompt", "query", "group", "beta_prompt", "beta_query",
                "r2", "residual_pearson", "n_genes"]]


def run_split(name: str) -> dict:
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.combine import residual_pearson_scores, to_profiles
    from stack_compositional.cpu_baselines import predict_split

    start = time.time()
    cond_path, folds_path = SPLITS[name]
    split = pd.read_csv(ROOT / cond_path)
    train_doubles = split.loc[(split["split"] == "train") & split["condition"].str.contains(r"\+"),
                              "condition"].tolist()
    folds = pd.read_csv(ROOT / folds_path, index_col="condition")["fold"] if folds_path else None
    effects = load_effects()
    ctxs = {m: EvalContext.load(PROC / f"{name}_{m}.npz") for m in ("halves", "all")}
    held = list(ctxs["halves"].truth.index)
    hvg = list(ctxs["halves"].panels["hvg2000"])
    assert hvg == list(ctxs["all"].panels["hvg2000"]), "HVG panel differs between modes"
    assert not set(held) & set(train_doubles), "held-out pair in training"

    preds, info = predict_split(effects, held, train_doubles, hvg, folds=folds)
    new_models = list(preds)
    frames = []
    for mode, ctx in ctxs.items():
        genes = list(ctx.truth.columns)
        profiles = {k: to_profiles(ctx.ctrl, v.loc[held, genes]) for k, v in preds.items()}
        sc = ctx.score(profiles)
        frames.append(sc[sc["model"].isin(new_models)].assign(truth=mode))
        frames.append(residual_pearson_scores(ctx, profiles).assign(truth=mode))
    new = pd.concat(frames, ignore_index=True)

    path = RESULTS / name / "scores.csv"
    old = pd.read_csv(path)
    keep = old[~old["model"].isin(new_models) & (old["metric"] != "residual_pearson")]
    merged = pd.concat([keep, new[old.columns]], ignore_index=True)
    merged.to_csv(path, index=False)

    if name in BEHAVIOR_SPLITS:
        behavior_rows(ctxs["halves"], effects).to_csv(RESULTS / name / "behavior.csv", index=False)
        info["behavior_csv"] = True
    med = (merged[(merged.panel == "hvg2000") & (merged.truth == "halves") & (merged.metric == "wmse")]
           .groupby("model")["value"].median())
    info.update(split=name, n_held=len(held), seconds=round(time.time() - start, 1),
                rows_kept=len(keep), rows_new=len(new),
                median_wmse_hvg_halves={k: round(float(v), 5) for k, v in med.items()})
    (RESULTS / name / "fit_info.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    from stack_compositional.report import archive_snapshot

    print(f"archived the current scores first: {archive_snapshot(RESULTS, note='before score_cpu.py')}", flush=True)
    start = time.time()
    print(f"[{0:5.0f}s] {len(args.splits)} splits on {args.workers} workers", flush=True)

    def report(info):
        w = f"w=({info['w1']}, {info['w2']}), ridge λ={info['ridge_lambda']:.3g}" if "w1" in info \
            else f"cross-fit weights by fold {info['weights_by_fold']}"
        med = info["median_wmse_hvg_halves"]
        line = " ".join(f"{k}={v}" for k, v in med.items() if k in ("additive", "weighted", "ridge",
                                                                     "prompt_only", "query_only"))
        print(f"[{time.time() - start:5.0f}s] done {info['split']} ({info['n_held']} pairs, "
              f"{info['seconds']}s): {w}; median wMSE {line}", flush=True)

    if args.workers == 1:
        for s in args.splits:
            report(run_split(s))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_split, s): s for s in args.splits}
            for f in as_completed(futures):
                try:
                    report(f.result())
                except Exception as e:  # report and keep going
                    print(f"[{time.time() - start:5.0f}s] FAILED {futures[f]}: {e!r}", flush=True)
    print(f"[{time.time() - start:5.0f}s] all done", flush=True)


if __name__ == "__main__":
    main()
