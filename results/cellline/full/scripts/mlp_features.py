import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stack_cellline.artifact import load_finetuned
from stack_cellline.predict import PredictConfig, query_rows
from stack_cellline.run import add_data_arguments, read_vocabulary, subset_of
from stack_cellline.xatlas import STAGES, load_stage
from stack_ttt.predict import mean_log_profile
from stack_ttt.retrieval import mean_embeddings

CONTROL = "__control__"


def main():
    p = argparse.ArgumentParser()
    add_data_arguments(p, test_genes=True)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--with-truth", action="store_true")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.stage == "test" and args.with_truth:
        p.error("test truth is loaded only by the final scorer, never here")
    out_file = args.out / f"features_{args.stage}.npz"
    if out_file.exists():
        p.error(f"{out_file} already exists")

    tic = time.time()
    vocab, gene_metadata, aliases = read_vocabulary(args)
    subset = subset_of(args)
    loaded = load_stage(args.obs, args.split, args.data, gene_metadata, vocab, args.source_line, args.target_line,
                        args.stage, subset, with_truth=args.with_truth, aliases=aliases)
    cells = loaded["cells"]
    load_seconds = time.time() - tic
    panel = [g for g in args.panel.read_text().split() if g]
    genes = sorted(cells.inputs)
    if not genes:
        raise SystemExit(f"stage {args.stage} has no genes to embed")
    if len(set(panel)) != len(panel) or not set(panel) <= set(cells.genes):
        raise SystemExit("panel has duplicates or genes outside the vocabulary")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned(args.checkpoint, None, device=device)
    model.eval()
    tic = time.time()
    rows = {g: cells.inputs[g] for g in genes} | {CONTROL: cells.source_controls}
    with torch.no_grad():
        means = mean_embeddings(model, cells.counts, rows, device=device)
    embed = np.stack([means[g] - means[CONTROL] for g in genes]).astype(np.float32)
    embed_seconds = time.time() - tic

    config = PredictConfig()
    q = query_rows(cells, config)
    query = mean_log_profile(cells.counts[q], cells.library[q], cells.genes, panel).to_numpy(dtype=np.float32)

    arrays = {"genes": np.array(genes, dtype=str), "panel": np.array(panel, dtype=str), "embed": embed,
              "control_embed": means[CONTROL].astype(np.float32), "query": query,
              "query_rows": np.asarray(q, dtype=np.int64)}
    if args.with_truth:
        ctrl = cells.query_controls
        base = mean_log_profile(cells.counts[ctrl], cells.library[ctrl], cells.genes, panel).to_numpy()
        delta = np.stack([mean_log_profile(cells.counts[cells.truth[g]], cells.library[cells.truth[g]],
                                           cells.genes, panel).to_numpy() - base for g in genes])
        arrays |= {"delta": delta.astype(np.float32), "control_profile": base.astype(np.float32)}

    settings = {"stage": args.stage, "with_truth": args.with_truth, "genes": len(genes), "panel": len(panel),
                "embed_dim": int(embed.shape[1]), "source_controls": int(len(cells.source_controls)),
                "query_controls": int(len(cells.query_controls)), "query_cells": int(len(q)),
                "predict_config": asdict(config), "aliases": len(aliases or {}), "report": loaded["report"],
                "load_seconds": load_seconds, "embed_seconds": embed_seconds}
    arrays["settings"] = np.array(json.dumps(settings, default=str))
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / f".features_{args.stage}.partial.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.rename(out_file)
    print(json.dumps({k: v for k, v in settings.items() if k != "report"}), flush=True)


if __name__ == "__main__":
    main()
