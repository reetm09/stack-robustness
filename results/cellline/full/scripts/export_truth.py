import argparse
import json
from pathlib import Path

import numpy as np
from stack_cellline.run import add_data_arguments, read_vocabulary, subset_of
from stack_cellline.xatlas import load_stage
from stack_robustness.evaluation import EvalContext


def main():
    p = argparse.ArgumentParser()
    add_data_arguments(p, test_genes=True)
    p.add_argument("--stage", required=True, choices=["val", "test"])
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--train-features", type=Path, required=True)
    p.add_argument("--expect-truth-cells", type=int, required=True)
    args = p.parse_args()
    out_file = args.out / f"truth_{args.stage}.npz"
    if out_file.exists():
        p.error(f"{out_file} exists")

    ctx = EvalContext.load(args.context)
    genes = list(ctx.panels["measured"])
    perts = list(ctx.truth.index)
    with np.load(args.reference, allow_pickle=False) as z:
        if [str(g) for g in z["panel"]] != genes:
            raise ValueError("reference uses another panel")
        pool = z["control_profile"].astype(np.float32)
        query = z["query"].astype(np.float32)
    if not np.allclose(query, ctx.ctrl[genes].to_numpy(), atol=1e-5):
        raise ValueError("query profile differs from the context")
    with np.load(args.train_features, allow_pickle=False) as z:
        if [str(g) for g in z["panel"]] != genes:
            raise ValueError("train features use another panel")
        mean_change = z["delta"].astype(np.float64).mean(axis=0).astype(np.float32)

    vocab, gene_metadata, aliases = read_vocabulary(args)
    loaded = load_stage(args.obs, args.split, args.data, gene_metadata, vocab, args.source_line, args.target_line,
                        args.stage, subset_of(args), with_truth=True, aliases=aliases, plan_only=True)
    plan = loaded["plan"]
    roles = sorted(plan["role"].astype(str).unique())
    truth_role = [r for r in roles if "truth" in r]
    if len(truth_role) != 1:
        raise ValueError(f"cannot identify the truth role among {roles}")
    counts = plan[plan["role"] == truth_role[0]].groupby("gene").size()
    n_truth = counts.reindex(perts).fillna(0).astype(np.int64).to_numpy()
    if int(n_truth.sum()) != args.expect_truth_cells or (n_truth == 0).any():
        raise ValueError(f"truth cells {int(n_truth.sum())}, expected {args.expect_truth_cells}")

    def de(tables, column, dtype):
        return np.stack([tables[q].reindex(genes)[column].to_numpy(dtype=np.float64) for q in perts]).astype(dtype)

    truth = ctx.truth.loc[perts, genes].to_numpy(dtype=np.float32)
    settings = {"format": "stack-cellline-truth/1", "stage": args.stage, "perturbations": len(perts),
                "genes": len(genes), "truth_cells": int(n_truth.sum()),
                "profiles": "mean log1p(counts / total_counts x 1e4), total_counts over all X-Atlas genes",
                "truth": "mean profile of each perturbation's HCT116 cells (<=256 per perturbation)",
                "control_pool": "mean profile of the stage's HCT116 control pool (2,000 cells); truth change = truth - control_pool",
                "query": "mean profile of the 384 HCT116 query cells every model started from; predicted change = prediction - query",
                "mean_training_change": "mean over training perturbations of (truth - training control pool): the mean baseline's change",
                "de_vs_control": "Wilcoxon (scanpy rank_genes_groups) of each perturbation's cells vs the control pool; pval_adj Benjamini-Hochberg within each perturbation",
                "de_vs_rest": "t-test_overestim_var vs all other perturbed cells of the stage; gives wMSE weights and top-100 genes"}
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / f".truth_{args.stage}.partial.npz"
    np.savez_compressed(tmp, settings=np.array(json.dumps(settings)), perturbations=np.array(perts),
                        genes=np.array(genes), truth=truth, control_pool=pool, query=query,
                        mean_training_change=mean_change, n_truth_cells=n_truth,
                        de_ctrl_score=de(ctx.de_vs_ctrl, "score", np.float32),
                        de_ctrl_pval=de(ctx.de_vs_ctrl, "pval", np.float64),
                        de_ctrl_pval_adj=de(ctx.de_vs_ctrl, "pval_adj", np.float64),
                        de_rest_score=de(ctx.de_vs_rest, "score", np.float32),
                        de_rest_pval_adj=de(ctx.de_vs_rest, "pval_adj", np.float64))
    tmp.rename(out_file)
    sig = (de(ctx.de_vs_ctrl, "pval_adj", np.float64) < 0.05).sum(axis=1)
    print(json.dumps({"out": str(out_file), "perturbations": len(perts), "truth_cells": int(n_truth.sum()),
                      "median_cells": float(np.median(n_truth)), "with_10_de": int((sig >= 10).sum()),
                      "mb": round(out_file.stat().st_size / 2**20, 1)}))


if __name__ == "__main__":
    main()
