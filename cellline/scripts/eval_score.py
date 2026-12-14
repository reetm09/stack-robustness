import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from stack_robustness import metrics as m
from stack_robustness.evaluation import EvalContext
from stack_robustness.scoring import score_profiles

CORE = ["pearson_deltactrl", "spearman_deltactrl_de", "de_pr_auc", "de_overlap", "spearman_effect_size"]
SHOW = CORE + ["wmse", "mse", "pearson_deltactrl_top", "direction_agreement"]
ALPHA = 0.05
STATE = {}


def load_profiles(path, profile, perts, cols):
    with np.load(path, allow_pickle=False) as z:
        frame = pd.DataFrame(z[profile].astype(float), index=[str(g) for g in z["genes"]],
                             columns=[str(g) for g in z["panel"]])
    if set(perts) - set(frame.index) or set(cols) - set(frame.columns):
        raise ValueError(f"{path}: missing perturbations or panel genes")
    return frame.loc[perts, cols]


def score_one(job):
    name, exclude_own = job
    pred, ctx, cols = STATE["models"][name], STATE["ctx"], STATE["cols"]
    args = (ctx.truth, ctx.ctrl, ctx.pert_ref, ctx.de_vs_ctrl, ctx.de_vs_rest)
    full = score_profiles(pred, *args)
    if exclude_own:
        position = {g: i for i, g in enumerate(cols)}
        parts = []
        for p in pred.index:
            use = cols if p not in position else cols[:position[p]] + cols[position[p] + 1:]
            parts.append(score_profiles(pred.loc[[p], use], *args).drop(columns="nir"))
        table = pd.concat(parts)
        table["nir"] = full["nir"]
    else:
        table = full
    rows = {}
    for p in pred.index:
        use = [g for g in cols if not (exclude_own and g == p)]
        c = ctx.ctrl[use].to_numpy()
        pv = pred.loc[p, use].to_numpy()
        sig = (ctx.de_vs_ctrl[p].reindex(use)["pval_adj"] < ALPHA).to_numpy()
        rows[p] = {"de_overlap": m.top_k_overlap(pv - c, sig), "n_true_de": int(sig.sum()),
                   "pred_effect": float(np.linalg.norm(pv - c))}
    return name, exclude_own, table.join(pd.DataFrame.from_dict(rows, orient="index"))


def summarize(tables, subset):
    summary = {}
    for name, t in tables.items():
        t = t.loc[subset]
        row = t.drop(columns=["n_true_de", "pred_effect"]).median(numeric_only=True)
        if t["pred_effect"].nunique() > 1:
            row["spearman_effect_size"] = stats.spearmanr(t["pred_effect"], t["n_true_de"]).statistic
        else:
            row["spearman_effect_size"] = np.nan
        summary[name] = row
    return pd.DataFrame(summary).T


def rank_models(summary, models):
    ranks = pd.DataFrame(index=models)
    for metric in CORE:
        ranks[metric] = summary.loc[models, metric].rank(ascending=False, method="min")
    first = (ranks == 1).sum(axis=1)
    mean_rank = ranks.mean(axis=1)
    order = sorted(models, key=lambda n: (-first[n], mean_rank[n]))
    return ranks.assign(first_places=first, mean_rank=mean_rank).loc[order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--train-features", type=Path, required=True)
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", required=True)
    p.add_argument("--min-de", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"{args.out} is not empty")

    ctx = EvalContext.load(args.context)
    cols = list(ctx.panels["measured"])
    perts = list(ctx.truth.index)
    with np.load(args.reference, allow_pickle=False) as z:
        if [str(g) for g in z["panel"]] != cols:
            raise ValueError("reference uses another panel")
        pool = pd.Series(z["control_profile"].astype(float), index=cols)
        query = pd.Series(z["query"].astype(float), index=cols)
    if not np.allclose(query.to_numpy(), ctx.ctrl[cols].to_numpy(), atol=1e-5):
        raise ValueError("query cells differ from the context's control reference")
    with np.load(args.train_features, allow_pickle=False) as z:
        if [str(g) for g in z["panel"]] != cols:
            raise ValueError("train features use another panel")
        if set(str(g) for g in z["genes"]) & set(perts):
            raise ValueError("train and evaluated perturbations overlap")
        mean_change = pd.Series(z["delta"].astype(float).mean(axis=0), index=cols)

    shift = pool - query
    ctx.ctrl = pool
    ctx.pert_ref = pool + mean_change
    models = {"control_baseline": pd.DataFrame([pool] * len(perts), index=perts),
              "mean_baseline": pd.DataFrame([pool + mean_change] * len(perts), index=perts)}
    sources = {}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        path, _, profile = rest.partition(":")
        profile = profile or "diff"
        models[name] = load_profiles(path, profile, perts, cols) + shift
        sources[name] = {"path": path, "profile": profile}
    if set(args.compare) - set(models):
        raise ValueError("--compare names a model that is not loaded")

    STATE.update(models=models, ctx=ctx, cols=cols)
    jobs = [(n, e) for e in (False, True) for n in models]
    with Pool(min(args.workers, len(jobs))) as pool_:
        results = pool_.map(score_one, jobs)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"context": str(args.context), "perturbations": len(perts), "panel": len(cols), "models": sources,
              "reference": "truth change vs the stage's control pool; each prediction's change vs the query cells it "
                           "started from; mean baseline = mean training change (train truth - train pool)",
              "core_metrics": CORE, "aggregate": "median over perturbations; spearman_effect_size across them",
              "rule": "most first places on the core metrics, ties by mean rank",
              "ranking_subset": f"perturbations with >= {args.min_de} true DE genes (Wilcoxon vs control pool, BH < 0.05)"}
    for exclude_own in (False, True):
        tag = "without_target" if exclude_own else "with_target"
        tables = {n: t for n, e, t in results if e == exclude_own}
        pd.concat(tables, names=["model", "perturbation"]).to_csv(args.out / f"scores_{tag}.csv")
        n_de = tables[args.compare[0]]["n_true_de"]
        subsets = {"all": perts, f"de{args.min_de}": list(n_de.index[n_de >= args.min_de])}
        report[tag] = {}
        for sname, subset in subsets.items():
            summary = summarize(tables, subset)
            summary.to_csv(args.out / f"summary_{tag}_{sname}.csv")
            ranking = rank_models(summary, list(args.compare))
            ranking.to_csv(args.out / f"ranking_{tag}_{sname}.csv")
            report[tag][sname] = {"perturbations": len(subset), "winner": ranking.index[0] if ranking["first_places"].max() > 0 else None,
                                  "ranking": ranking.reset_index().to_dict(orient="records"),
                                  "summary": summary.round(5).reset_index().to_dict(orient="records")}
            print(f"== {tag} / {sname} ({len(subset)} perturbations)")
            print(summary[SHOW].round(4).to_string())
            print(ranking.round(2).to_string())
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
