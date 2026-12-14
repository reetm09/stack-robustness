"""Fine-tune STACK on one S-gene seed's training pairs (step 8; GPU, on GPU2).

In short: two modes.
- **sweep** (on a `_val` split): train on the training pairs, and every `--val-every` steps predict
  the validation pairs and grade them by wMSE. Used to choose the settings (scope, step, raw vs diff).
- **final** (on a test split, after PROTOCOL.md is frozen): train with the chosen settings, stop at the
  chosen step, then predict the test pairs once and score them. Test pairs are never looked at
  during training.

    # usually via compositional/cluster/s_gene.sh; directly:
    python compositional/scripts/finetune_run.py sweep --split s_gene_seed0_val --scope final_block \
        --out results/compositional/stack/finetune/sweep/s_gene_seed0_final_block --wandb
    python compositional/scripts/finetune_run.py final --split s_gene_seed0 --scope final_block --stop-at 1000 \
        --out results/compositional/stack/finetune/final/s_gene_seed0

Technical details:
- The logic is in `stack_compositional.finetune` (recipe, guards, validation); this file loads data,
  connects Weights & Biases, and saves.
- Cells: `load_norman` with the singles, control and the **training** doubles only; `check_loaded`
  stops the run if any held-out double is present. Pools: `make_pools` (all singles + control,
  seed 0), so the "infer" cells match the S-all frozen run.
- `--dry-run` reads the split and prints what would run, without loading cells or the model.
- `--wandb` (off by default): live training loss and validation wMSE. The local files are the record;
  wandb is only for watching. `WANDB_MODE=offline` keeps it on the machine.
- Outputs in `--out`:
  - both modes: `history.jsonl`, `run.json` (settings, counts, cost, GPU), `log.txt` is the tee'd log;
  - sweep: `val_curve.jsonl`, `val_scores.csv`, `adapter_step{n}.pt` at every check;
  - final: `adapter_step{n}.pt` (the stop step), `finetuned.npz` (pairs raw/diff/query, both orders,
    `stack_run.save_run` format) and `scores.csv` (halves and all-cells truth).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
PROC = ROOT / "data/processed/compositional"
SPLITS = ROOT / "splits/compositional"
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:7.0f}s] {message}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["sweep", "final"])
    p.add_argument("--split", required=True, help="sweep: s_gene_seed{k}_val; final: s_gene_seed{k}")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", default="final_block", choices=["final_block", "all_cross_cell"])
    p.add_argument("--steps", type=int, default=2000, help="length of the learning-rate schedule")
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--stop-at", type=int, default=None, help="final: the step chosen on validation")
    p.add_argument("--limit", type=int, default=None, help="sweep: only the first N validation pairs (mini run)")
    p.add_argument("--seed", type=int, default=0, help="training seed (windows, adapter init)")
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "data/raw/stack/bc_large_aligned.ckpt")
    p.add_argument("--vocab", type=Path, default=ROOT / "data/raw/stack_vocab/basecount_1000per_15000max.pkl")
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw/norman/NormanWeissman2019_filtered.h5ad")
    p.add_argument("--log-every", type=int, default=25, help="print a training progress line every N steps")
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    p.add_argument("--wandb-project", default="stack-exp2")
    p.add_argument("--wandb-entity", default=None, help="team or user; default: your wandb default entity")
    p.add_argument("--wandb-group", default=None, help="default: <mode>_<scope>")
    p.add_argument("--dry-run", action="store_true", help="print the plan; load no cells and no model")
    args = p.parse_args()
    if args.mode == "sweep" and not args.split.endswith("_val"):
        p.error("sweep runs on a validation split (s_gene_seed{k}_val); test pairs are for the final run only")
    if args.mode == "final" and args.split.endswith("_val"):
        p.error("final runs on the test split (s_gene_seed{k})")
    if args.mode == "final" and args.stop_at is None:
        p.error("final needs --stop-at (the step chosen on validation, from PROTOCOL.md)")
    if args.mode == "final" and args.limit:
        p.error("--limit is for sweep mini runs only")
    return args


def main() -> None:
    from stack_compositional import finetune as ft

    args = parse_args()
    split = ft.read_split(SPLITS / f"{args.split}_conditions.csv")
    if args.limit:
        split["held"] = split["held"][: args.limit]
    config = ft.FinetuneConfig(scope=args.scope, steps=args.steps, val_every=args.val_every, seed=args.seed)
    n_tasks = len(ft.training_tasks(split["train"]))
    log(f"{args.mode} {args.split}: {len(split['train'])} training pairs ({n_tasks} tasks), "
        f"{len(split['held'])} {split['held_as']} pairs; scope {args.scope}, steps {args.steps}, "
        f"{'checks every ' + str(args.val_every) if args.mode == 'sweep' else 'stop at ' + str(args.stop_at)}")
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "split": args.split, "train": split["train"], "held": split["held"],
                          "config": vars(config) if hasattr(config, "__dict__") else str(config)}, indent=1,
                         default=str))
        return

    import torch
    from stack_robustness.evaluation import EvalContext
    from stack_robustness.genes import load_stack_genes
    from stack_ttt.model import load_stack
    from stack_ttt.norman import load_norman

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    args.out.mkdir(parents=True, exist_ok=True)

    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        panel = z["genes"].tolist()
    vocab = load_stack_genes(args.vocab)
    missing = sorted(set(panel) - set(vocab))
    assert not missing, f"{len(missing)} panel genes are not in STACK's vocabulary, e.g. {missing[:5]}"

    cells = load_norman(args.raw, vocab, conditions=ft.conditions_to_load(split))
    ft.check_loaded(cells.condition, split)
    pools = ft.make_pools(cells.condition, split["singles"])
    log(f"loaded {cells.counts.shape[0]} cells (singles, control, training doubles) x {len(vocab)} genes; device {device}")

    model, _ = load_stack(args.checkpoint, device=device)
    log(f"model loaded from {args.checkpoint.name}")

    on_step = on_check_done = None
    run = None
    if args.wandb:
        import wandb

        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group or f"{args.mode}_{args.scope}",
                         name=f"{args.split}_{args.scope}" + (f"_stop{args.stop_at}" if args.stop_at else ""),
                         dir=str(args.out), config={**vars(args), "out": str(args.out), "checkpoint": str(args.checkpoint),
                                                    "vocab": str(args.vocab), "raw": str(args.raw),
                                                    "n_train_pairs": len(split["train"]), "n_held": len(split["held"])})

        def on_step(r):
            run.log({"train/" + k: r[k] for k in ("loss", "recon_loss", "mmd_loss", "sw_loss", "cls_loss")}
                    | {"train/lr": r["lr"]}, step=r["step"])

        def on_check_done(step, numbers):
            run.log({"val/" + k: v for k, v in numbers.items() if v is not None}, step=step)

        log(f"wandb: {run.url}")

    validator = None
    if args.mode == "sweep":
        ctx = EvalContext.load(PROC / f"{args.split}_halves.npz")
        validator = ft.Validator(cells, pools, split["held"], ctx, args.vocab, panel, args.out, draws=args.draws,
                                 batch_size=args.batch_size, log=log)

    result = ft.finetune(model, cells, split, pools, config, args.out, device=device, validator=validator,
                         on_step=on_step, on_check_done=on_check_done, stop_at=args.stop_at, log=log,
                         log_every=args.log_every)

    if args.mode == "final":
        final(args, model, cells, pools, split, panel, ft)

    summary = json.loads((args.out / "run.json").read_text())
    summary |= {"mode": args.mode, "split": args.split, "args": {k: str(v) for k, v in vars(args).items()},
                "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                "n_cells": int(cells.counts.shape[0])}
    (args.out / "run.json").write_text(json.dumps(summary, indent=1))
    if run is not None:
        run.summary.update({"seconds": result["seconds"], "check_seconds": result["check_seconds"]})
        run.finish()
    log("done")


def final(args, model, cells, pools, split, panel, ft) -> None:
    """Save the adapters, predict the test pairs once (both orders), save and score."""
    from stack_compositional.stack_run import predict_pairs, save_run
    from stack_robustness.evaluation import EvalContext

    ft.save_adapter(args.out / f"adapter_step{args.stop_at}.pt", model)
    t = time.time()
    preds = predict_pairs(model, cells, pools, ft.both_orders(split["held"]), args.vocab, panel, num_steps=1,
                          draws=args.draws, batch_size=args.batch_size, log=log)
    log(f"predicted {len(split['held'])} test pairs in both orders in {time.time() - t:.0f}s")
    save_run(args.out / "finetuned.npz", pairs=preds, meta={"split": args.split, "scope": args.scope,
                                                            "stop_at": args.stop_at, "steps": args.steps})
    frames = []
    for mode in ("halves", "all"):
        ctx = EvalContext.load(PROC / f"{args.split}_{mode}.npz")
        frames.append(ft.score_orders(ctx, preds, split["held"]).assign(truth=mode))
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(args.out / "scores.csv", index=False)
    numbers = ft.selection_numbers(scores[scores.truth == "halves"])
    log("test median wMSE (hvg2000, halves): " + ", ".join(f"{k} {v:.4f}" for k, v in numbers.items() if v is not None))


if __name__ == "__main__":
    main()
