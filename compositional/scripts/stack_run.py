"""Run frozen STACK on one split's held-out pairs, in both orders (step 6; GPU, on GPU2).

In short: loads the released STACK model and the single-gene and control cells (never any
double-perturbation cells), then predicts every held-out pair of the chosen split in both prompt
orders. Optionally it also predicts every single gene (for the `weighted` arm) and computes each
single gene's STACK embedding (for `stack_embed_ridge`). With `--score`, it grades the predictions
straight away against the split's saved context, which is a quick sanity check for the smoke test.

    # on GPU2, via compositional/cluster/smoke.sh or s_all.sh; directly:
    python compositional/scripts/stack_run.py --split s_all --limit 3 --score --out results/compositional/stack/smoke

Technical details:
- The prediction logic is in `stack_compositional.stack_run`; this file loads data and saves.
- Cells: `stack_ttt.norman.load_norman` with only the singles and control. Pools are
  `single_pools(seed=0)`, and only the "infer" half is used (decision 2026-12-06). Genes are matched
  case-insensitively, with no alias renaming (our contexts also match names directly).
- The panel is our contexts' 11,789 genes (from `profiles_all.npz`), all of which are in STACK's
  vocabulary (checked).
- Outputs in `--out`:
  - `frozen.npz`: pairs {raw, diff, query}, optionally singles {raw, diff, query} and embeddings
    (see `stack_run.save_run`);
  - `run.json`: arguments, counts, timings and device;
  - `scores.csv` with `--score`: halves and all-cells scores of pairs_raw / pairs_diff / pairs_query
    for the canonical order, in the long format.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
PROC = ROOT / "data/processed/compositional"
SPLIT_FILES = {"s_all": "splits/compositional/s_all_conditions.csv",
               "s_shared": "splits/norman2019_conditions.csv"}
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:7.0f}s] {message}", flush=True)


def split_file(split: str) -> Path:
    if split in SPLIT_FILES:
        return ROOT / SPLIT_FILES[split]
    return ROOT / "splits/compositional" / f"{split}_conditions.csv"  # s_gene_seed{k}[_val]


def held_and_singles(split: str) -> tuple[list, list]:
    f = pd.read_csv(split_file(split))
    held = f.loc[f["split"].isin(["test", "val"]), "condition"].tolist()
    singles = f.loc[~f["condition"].str.contains(r"\+") & (f["condition"] != "control"), "condition"].tolist()
    return held, singles


def main() -> None:
    from stack_compositional.stack_run import (
        CONTROL, effect_embeddings, predict_pairs, predict_singles, save_run,
    )

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", required=True, help="s_all, s_shared, or s_gene_seed{k}[_val]")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="only the first N held-out pairs (smoke test)")
    p.add_argument("--singles", action="store_true", help="also predict every single gene (for `weighted`)")
    p.add_argument("--embeddings", action="store_true", help="also compute control-subtracted embeddings (D4)")
    p.add_argument("--score", action="store_true", help="grade the pair predictions against the split's contexts")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "data/raw/stack/bc_large_aligned.ckpt")
    p.add_argument("--vocab", type=Path, default=ROOT / "data/raw/stack_vocab/basecount_1000per_15000max.pkl")
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw/norman/NormanWeissman2019_filtered.h5ad")
    p.add_argument("--steps", type=int, default=1, help="generation steps T (Study 1/4 default 1)")
    p.add_argument("--draws", type=int, default=2, help="generation draws per transfer (median)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto, cuda or cpu")
    args = p.parse_args()

    import torch
    from stack_robustness.genes import load_stack_genes
    from stack_ttt.model import load_stack
    from stack_ttt.norman import load_norman, single_pools

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    args.out.mkdir(parents=True, exist_ok=True)
    held, singles = held_and_singles(args.split)
    if args.limit:
        held = held[: args.limit]
    pair_orders = [q for p_ in held for q in (p_, "+".join(p_.split("+")[::-1]))]
    needed_singles = sorted({g for p_ in held for g in p_.split("+")} | (set(singles) if args.singles or args.embeddings else set()))
    log(f"split {args.split}: {len(held)} pairs ({len(pair_orders)} pair-orders), {len(needed_singles)} singles; device {device}")

    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        panel = z["genes"].tolist()
    vocab = load_stack_genes(args.vocab)
    missing = sorted(set(panel) - set(vocab))
    assert not missing, f"{len(missing)} panel genes are not in STACK's vocabulary, e.g. {missing[:5]}"

    cells = load_norman(args.raw, vocab, conditions=set(needed_singles) | {CONTROL})
    assert not any("+" in c for c in set(cells.condition)), "double-perturbation cells must never be loaded"
    pools = single_pools(cells.condition, needed_singles + [CONTROL], seed=0)
    log(f"loaded {cells.counts.shape[0]} single/control cells x {len(vocab)} genes")

    model, _ = load_stack(args.checkpoint, device=device)
    log(f"model loaded from {args.checkpoint.name}")

    timings = {}
    t = time.time()
    pairs = predict_pairs(model, cells, pools, pair_orders, args.vocab, panel, args.steps, args.draws,
                          args.batch_size, log=log)
    timings["pairs_s"] = round(time.time() - t, 1)
    single_preds = emb = None
    if args.singles:
        t = time.time()
        single_preds = predict_singles(model, cells, pools, singles, args.vocab, panel, args.steps, args.draws,
                                       args.batch_size, log=log)
        timings["singles_s"] = round(time.time() - t, 1)
    if args.embeddings:
        t = time.time()
        emb = effect_embeddings(model, cells, pools, singles, device=device)
        timings["embeddings_s"] = round(time.time() - t, 1)

    meta = {k: str(v) for k, v in vars(args).items()} | {
        "device": device, "n_pairs": len(held), "n_pair_orders": len(pair_orders), "n_cells": int(cells.counts.shape[0]),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "timings": timings,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None}
    save_run(args.out / "frozen.npz", pairs=pairs, singles=single_preds, embeddings=emb, meta=meta)
    (args.out / "run.json").write_text(json.dumps(meta, indent=1))
    log(f"wrote {args.out / 'frozen.npz'}; timings {timings}")

    if args.score:
        score(args, pairs, held)


def score(args, pairs: dict, held: list) -> None:
    """Grade the canonical-order predictions (raw, diff, query) for a quick check."""
    from stack_robustness.evaluation import EvalContext

    frames = []
    for mode in ("halves", "all"):
        ctx = EvalContext.load(PROC / f"{args.split}_{mode}.npz")
        cols = list(ctx.truth.columns)
        preds = {f"stack_frozen_{k}": pairs[k].loc[held, cols] for k in ("raw", "diff", "query")}
        sc = ctx.score(preds, perturbations=held)
        frames.append(sc.assign(truth=mode))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.out / "scores.csv", index=False)
    med = (out[(out.panel == "hvg2000") & (out.truth == "halves") & (out.metric == "wmse")]
           .groupby("model")["value"].median().sort_values())
    log("median wMSE on these pairs (hvg2000, halves):\n" + med.round(4).to_string())


if __name__ == "__main__":
    main()
