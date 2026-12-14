import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from stack_cellline.predict import PredictConfig, query_rows
from stack_cellline.run import add_data_arguments, read_vocabulary, subset_of
from stack_cellline.xatlas import STAGES, load_stage
from stack_robustness.de import rank_genes
from stack_robustness.evaluation import EvalContext

CONTROL = "__control__"


def log_normalize(counts, library, columns):
    x = sparse.csr_matrix(counts[:, columns], dtype=np.float64)
    x = sparse.diags(1e4 / np.asarray(library, dtype=np.float64)) @ x
    x.data = np.log1p(x.data)
    return x.tocsr().astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    add_data_arguments(p, test_genes=True)
    p.add_argument("--stage", required=True, choices=[s for s in STAGES if s != "train"])
    p.add_argument("--final", action="store_true")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--train-features", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "test" and not args.final:
        p.error("the test stage is scored once, at the end: pass --final")
    out_file = args.out / f"eval_{args.stage}.npz"
    if out_file.exists():
        p.error(f"{out_file} already exists")

    tic = time.time()
    vocab, gene_metadata, aliases = read_vocabulary(args)
    loaded = load_stage(args.obs, args.split, args.data, gene_metadata, vocab, args.source_line, args.target_line,
                        args.stage, subset_of(args), with_truth=True, aliases=aliases)
    cells = loaded["cells"]
    load_seconds = time.time() - tic
    panel = [g for g in args.panel.read_text().split() if g]
    position = {g: i for i, g in enumerate(cells.genes)}
    columns = [position[g] for g in panel]
    perts = sorted(cells.truth)

    rows, labels = [], []
    for g in perts:
        rows.append(np.asarray(cells.truth[g]))
        labels += [g] * len(cells.truth[g])
    ctrl_rows = np.asarray(cells.query_controls)
    rows.append(ctrl_rows)
    labels += [CONTROL] * len(ctrl_rows)
    rows = np.concatenate(rows)
    x = log_normalize(cells.counts[rows], cells.library[rows], columns)
    adata = ad.AnnData(X=x, obs=pd.DataFrame({"condition": pd.Categorical(labels)}, index=[str(i) for i in range(len(labels))]),
                       var=pd.DataFrame(index=panel))

    label = np.asarray(labels)
    truth = pd.DataFrame(np.vstack([np.asarray(x[label == g].mean(axis=0)).ravel() for g in perts]),
                         index=perts, columns=panel)
    q = query_rows(cells, PredictConfig())
    ctrl = pd.Series(np.asarray(log_normalize(cells.counts[q], cells.library[q], columns).mean(axis=0)).ravel(),
                     index=panel)

    pool = np.asarray(x[label == CONTROL].mean(axis=0)).ravel()
    args.out.mkdir(parents=True, exist_ok=True)
    ref_tmp = args.out / f".reference_{args.stage}.partial.npz"
    np.savez(ref_tmp, panel=np.array(panel), control_profile=pool, query=ctrl.to_numpy(),
             control_cells=np.int64(len(ctrl_rows)), query_cells=np.int64(len(q)))
    ref_tmp.rename(args.out / f"reference_{args.stage}.npz")

    with np.load(args.train_features, allow_pickle=False) as z:
        if list(z["panel"]) != panel:
            raise ValueError("train features use another panel")
        if set(z["genes"].tolist()) & set(perts):
            raise ValueError("train and evaluated genes overlap")
        pert_ref = pd.Series((z["control_profile"][None] + z["delta"]).mean(axis=0), index=panel)

    tic = time.time()
    de_ctrl = rank_genes(adata, "condition", reference=CONTROL, method="wilcoxon")
    de_ctrl_seconds = time.time() - tic
    tic = time.time()
    de_rest = rank_genes(adata[adata.obs["condition"] != CONTROL].copy(), "condition", reference="rest")
    de_rest_seconds = time.time() - tic

    ctx = EvalContext(
        truth=truth,
        ctrl=ctrl,
        pert_ref=pert_ref,
        de_vs_ctrl={g: de_ctrl[g] for g in perts},
        de_vs_rest={g: de_rest[g] for g in perts},
        baselines={"control_baseline": pd.DataFrame([ctrl] * len(perts), index=perts),
                   "mean_baseline": pd.DataFrame([pert_ref] * len(perts), index=perts)},
        panels={"measured": panel},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / f".eval_{args.stage}.partial.npz"
    ctx.save(tmp)
    tmp.rename(out_file)
    info = {"stage": args.stage, "perturbations": len(perts), "panel": len(panel),
            "truth_cells": int(sum(len(cells.truth[g]) for g in perts)), "control_cells": int(len(ctrl_rows)),
            "ctrl_reference": f"{len(q)} query cells (PredictConfig defaults), as in diff",
            "mean_baseline": "mean of training genes' HCT116 profiles",
            "de_vs_ctrl": "wilcoxon vs the stage's HCT116 control pool, Benjamini-Hochberg",
            "de_vs_rest": "t-test_overestim_var vs all other perturbed cells of the stage",
            "aliases": len(aliases or {}), "load_seconds": load_seconds,
            "de_ctrl_seconds": de_ctrl_seconds, "de_rest_seconds": de_rest_seconds}
    (args.out / f"eval_{args.stage}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
