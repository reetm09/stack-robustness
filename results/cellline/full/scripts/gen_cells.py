import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from stack_cellline.artifact import load_finetuned
from stack_cellline.predict import PredictConfig, _seeds, query_rows
from stack_cellline.run import add_data_arguments, read_vocabulary, subset_of
from stack_cellline.xatlas import load_stage
from stack_ttt.predict import generate

CONTROL = "control"


def log_normalize(counts, library, columns):
    x = sparse.csr_matrix(counts, dtype=np.float64)[:, columns]
    x = sparse.diags(1e4 / np.asarray(library, dtype=np.float64)) @ x
    x = x.tocsr()
    x.data = np.log1p(x.data)
    return x.astype(np.float32)


def write(path, blocks, labels, panel):
    adata = ad.AnnData(X=sparse.vstack(blocks).tocsr(),
                       obs=pd.DataFrame({"perturbation": pd.Categorical(labels)},
                                        index=[f"c{i}" for i in range(len(labels))]),
                       var=pd.DataFrame(index=panel))
    tmp = path.with_name("." + path.name + ".partial")
    adata.write_h5ad(tmp)
    tmp.rename(path)
    return adata.shape


def main():
    p = argparse.ArgumentParser()
    add_data_arguments(p, test_genes=True)
    p.add_argument("--stage", default="val", choices=["val", "test"])
    p.add_argument("--final", action="store_true")
    p.add_argument("--name", required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--write-real", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.stage == "test" and not args.final:
        p.error("the test stage is for the final scoring only: pass --final")
    pred_path = args.out / f"pred_{args.name}_{args.stage}.h5ad"
    real_path = args.out / f"real_{args.stage}.h5ad"
    for path in [pred_path] + ([real_path] if args.write_real else []):
        if path.exists():
            p.error(f"{path} already exists")

    tic = time.time()
    vocab, gene_metadata, aliases = read_vocabulary(args)
    loaded = load_stage(args.obs, args.split, args.data, gene_metadata, vocab, args.source_line, args.target_line,
                        args.stage, subset_of(args), with_truth=args.write_real, aliases=aliases)
    cells = loaded["cells"]
    load_seconds = time.time() - tic
    panel = [g for g in args.panel.read_text().split() if g]
    position = {g: i for i, g in enumerate(cells.genes)}
    columns = [position[g] for g in panel]
    genes = sorted(cells.inputs)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.write_real:
        blocks, labels = [], []
        for g in genes:
            r = np.asarray(cells.truth[g])
            blocks.append(log_normalize(cells.counts[r], cells.library[r], columns))
            labels += [g] * len(r)
        r = np.asarray(cells.query_controls)
        blocks.append(log_normalize(cells.counts[r], cells.library[r], columns))
        labels += [CONTROL] * len(r)
        real_shape = write(real_path, blocks, labels, panel)
        print(json.dumps({"real": str(real_path), "shape": real_shape}), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_finetuned(args.checkpoint, args.adapter, device=device)
    config = PredictConfig()
    seed = _seeds(config)[0]
    q = query_rows(cells, config)
    q_counts, q_library = cells.counts[q], cells.library[q]

    def gen(prompt_rows):
        out = generate(model, cells.counts[prompt_rows], q_counts, cells.genes, args.vocab,
                       num_steps=config.num_steps, seed=seed, batch_size=args.batch_size)
        return log_normalize(out, q_library, columns)

    tic = time.time()
    blocks, labels = [], []
    with torch.no_grad():
        blocks.append(gen(cells.source_controls))
        labels += [CONTROL] * len(q)
        every = max(1, len(genes) // 20)
        for i, g in enumerate(genes, 1):
            blocks.append(gen(cells.inputs[g]))
            labels += [g] * len(q)
            if i % every == 0 or i == len(genes):
                print(f"[gen_cells] {args.name}: {i}/{len(genes)} genes in {time.time() - tic:.0f}s", flush=True)
    pred_shape = write(pred_path, blocks, labels, panel)
    info = {"name": args.name, "adapter": None if args.adapter is None else str(args.adapter), "stage": args.stage,
            "genes": len(genes), "panel": len(panel), "query_cells": int(len(q)), "seed": int(seed),
            "draws": 1, "num_steps": config.num_steps, "control": "cells generated from the control prompt",
            "normalization": "log1p(counts / query-cell total_counts * 1e4)", "shape": pred_shape,
            "load_seconds": load_seconds, "generate_seconds": time.time() - tic}
    (args.out / f"pred_{args.name}_{args.stage}.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    print(json.dumps(info, default=str), flush=True)


if __name__ == "__main__":
    main()
