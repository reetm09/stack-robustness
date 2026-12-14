import argparse
import json
from pathlib import Path

import pandas as pd
import polars as pl

HIGHER = {"overlap_at_N": True, "overlap_at_50": True, "overlap_at_100": True, "overlap_at_200": True,
          "overlap_at_500": True, "precision_at_N": True, "precision_at_50": True, "precision_at_100": True,
          "precision_at_200": True, "precision_at_500": True, "de_spearman_sig": True, "de_direction_match": True,
          "de_spearman_lfc_sig": True, "de_sig_genes_recall": True, "de_nsig_counts_real": None,
          "de_nsig_counts_pred": None, "pr_auc": True, "roc_auc": True, "pearson_delta": True, "mse": False,
          "mae": False, "mse_delta": False, "mae_delta": False, "discrimination_score_l1": True,
          "discrimination_score_l2": True, "discrimination_score_cosine": True, "pearson_edistance": True,
          "clustering_agreement": True}
CORE = ["pearson_delta", "de_spearman_lfc_sig", "pr_auc", "overlap_at_N"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--min-de", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    schema = {"target": pl.Utf8, "feature": pl.Utf8}
    n_de = (pl.scan_csv(args.dir / "real_de.csv", schema_overrides=schema).filter(pl.col("fdr") < 0.05)
            .group_by("target").len().collect().to_pandas().set_index("target")["len"])
    res = {}
    for name in args.models:
        d = pl.read_csv(args.dir / f"celleval2_{name}" / "results.csv").to_pandas().set_index("perturbation")
        res[name] = d.select_dtypes("number")
    perts = res[args.models[0]].index
    true_de = pd.Series(n_de, dtype=float).reindex(perts).fillna(0)
    report = {}
    for sub, mask in (("all", true_de >= 0), (f"de{args.min_de}", true_de >= args.min_de)):
        table = pd.DataFrame({n: d.loc[mask[mask].index].mean() for n, d in res.items()})
        pred_counts = {n: d.loc[mask[mask].index, "de_nsig_counts_pred"] for n, d in res.items()
                       if "de_nsig_counts_pred" in d}
        for n, c in pred_counts.items():
            table.loc["spearman_effect_size", n] = pd.Series(c).corr(true_de[mask], method="spearman")
        best = {}
        for metric in table.index:
            direction = HIGHER.get(metric, True if metric == "spearman_effect_size" else None)
            if direction is None or table.loc[metric].isna().all():
                continue
            best[metric] = table.loc[metric].idxmax() if direction else table.loc[metric].idxmin()
        core = CORE + ["spearman_effect_size"]
        wins = pd.Series({n: sum(best.get(m) == n for m in core) for n in args.models})
        report[sub] = {"perturbations": int(mask.sum()), "core_wins": wins.to_dict(),
                       "best": best, "means": table.round(5).to_dict()}
        print(f"== {sub} ({int(mask.sum())} perturbations), mean over perturbations")
        print(table.round(4).assign(best=pd.Series(best)).to_string())
        print("core wins:", wins.to_dict())
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
