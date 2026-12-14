"""Fine-tune STACK on a target cell line (Study 1) and save the adapters.

Python API only. The caller loads the cells (CellLineData) and the split (Split); a file
loader and a command line wait for the team to confirm the X-Atlas/Orion schema and the
split format. See README.md.

Training reuses stack_ttt unchanged: LoRA adapters on the final block's cross-cell
attention and the decoder ("final_block"), plus the unmasking classifier f_CLS, trained by
stack_ttt.adapt.adapt with STACK's fine-tuning loss and a frozen teacher (the base model,
adapters off). Only the training genes and the training control pool enter training.

Validation loss is measured on fixed windows of the validation genes, with the validation
control pool as queries: before training (the adapters start at zero, so this is zero-shot
STACK), every `val_every` steps through adapt()'s monitor hook, and after the last step.
The monitor does not change the training run. The adapters and f_CLS of the step with the
lowest validation loss are kept as adapter_best.pt beside the last step's adapter.pt; that
step may be 0, which is zero-shot STACK. Choosing among steps uses validation genes only.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from stack_ttt.adapt import COMPONENTS, AdaptConfig, adapt
from stack_ttt.lora import inject_lora, stack_targets
from stack_ttt.model import load_stack
from stack_ttt.objective import teacher_embeddings, ttt_loss
from stack_ttt.windows import task_window

from .artifact import save_adapter, save_adapter_state, snapshot
from .tasks import CellLineData, Split, training_tasks, validation_rows


def _default_adapt() -> AdaptConfig:
    # The shared adapter's defaults in ttt/scripts/norman_ttt.py. Not tuned for any cell line.
    return AdaptConfig(steps=2000, lr=1e-4, weight_decay=0.01, schedule="cosine", warmup=0.1, seed=0)


@dataclass(frozen=True)
class FinetuneConfig:
    scope: str = "final_block"  # or "all_cross_cell" (stack_ttt.lora.stack_targets)
    rank: int = 8
    alpha: float = 16.0
    adapt: AdaptConfig = field(default_factory=_default_adapt)
    val_windows: int = 2  # fixed windows per validation gene
    val_seed: int = 0
    val_every: int = 200  # validation every this many steps, keeping the best step; 0: before and after only


@dataclass
class FinetuneResult:
    model: torch.nn.Module  # in eval mode, the last step's adapters loaded
    adapter_path: Path
    val_before: dict
    val_after: dict
    history: list
    seconds: float
    curve: list = field(default_factory=list)  # per validation: step and mean loss components
    best_step: Optional[int] = None  # with val_every > 0: the step of lowest validation loss
    val_best: Optional[dict] = None
    best_adapter_path: Optional[Path] = None


def validation_loss(model, counts, rows: dict, config: FinetuneConfig, device="cpu") -> dict:
    """Mean loss components over fixed windows of each validation gene, then over genes.

    Each call draws the same windows and the same masking and context draws, inside a forked
    torch random state, so it neither depends on nor disturbs the training draws. The model is
    evaluated with every parameter frozen, as load_finetuned returns it, so the loss before
    training equals zero-shot STACK's; the trainable flags are restored afterwards.
    """
    a = config.adapt
    was_training = model.training
    trainable = [p.requires_grad for p in model.parameters()]
    model.eval()
    model.requires_grad_(False)
    try:
        return _validation_loss(model, counts, rows, config, a, device)
    finally:
        for p, flag in zip(model.parameters(), trainable):
            p.requires_grad_(flag)
        model.train(was_training)


def _validation_loss(model, counts, rows, config, a, device) -> dict:
    devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    per_gene = {}
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        for i, (gene, (prompt, query, target)) in enumerate(rows.items()):
            values = []
            for w in range(config.val_windows):
                seeds = np.random.SeedSequence([config.val_seed, i, w])
                rng = np.random.default_rng(seeds)
                # Same window layout as training (stack_ttt.adapt._window_loss), including what the
                # revealed positions show (`a.reveal`: target cells, or more prompt cells).
                observed, truth, revealed = task_window(counts, prompt, query, target, a.n_cells, a.n_kept, rng,
                                                        reveal=a.reveal)
                observed = torch.from_numpy(observed)[None].to(device)
                truth = torch.from_numpy(truth)[None].to(device)
                revealed = None if revealed is None else torch.from_numpy(revealed)[None].to(device)
                torch.manual_seed(int(seeds.generate_state(1)[0]))
                out = ttt_loss(model, observed, truth, a.n_kept, teacher_embeddings(model, truth), a.weights,
                               revealed=revealed)
                values.append({k: float(out[k]) for k in COMPONENTS})
            per_gene[gene] = {k: float(np.mean([v[k] for v in values])) for k in COMPONENTS}
    mean = {k: float(np.mean([g[k] for g in per_gene.values()])) for k in COMPONENTS}
    return {**mean, "per_gene": per_gene}


def finetune(checkpoint, data: CellLineData, split: Split, out_dir, config: FinetuneConfig = FinetuneConfig(),
             device="cpu") -> FinetuneResult:
    """Train adapters on the training genes and write to `out_dir`:
      adapter.pt      the adapters and f_CLS (stack_cellline.artifact; load with load_finetuned)
      history.jsonl   per training step: the task, learning rate and loss components
      val.json        validation loss before (zero-shot) and after training, and at the best
                      step, per gene and mean
      run.json        the settings, the cost and the mean validation losses
    and with config.val_every > 0:
      adapter_best.pt the adapters and f_CLS at the step of lowest validation loss
      val_curve.jsonl per validation check: the step and the mean loss components
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells, pools, tasks = training_tasks(data, split)
    rows = validation_rows(data, split)
    _log(f"{len(tasks)} training genes, {len(rows)} validation genes, "
         f"{len(split.train_controls)}/{len(split.val_controls)} training/validation control cells")

    model, _ = load_stack(checkpoint, device=device)
    targets = stack_targets(model, config.scope)
    inject_lora(model, targets, rank=config.rank, alpha=config.alpha)
    cls_frozen = {k: v.clone() for k, v in model.cls.state_dict().items()}

    checks, best = [], {}  # every validation result, and the lowest one's index and snapshot

    def monitor(m):
        result = validation_loss(m, cells.counts, rows, config, device)
        checks.append(result)
        if not best or result["loss"] < checks[best["index"]]["loss"]:  # ties keep the earlier step
            best.update(index=len(checks) - 1, state=snapshot(m))
        _log(f"validation loss {len(checks)}: {result['loss']:.4f}")
        return {k: result[k] for k in COMPONENTS}

    if config.val_every > 0:
        trained = adapt(model, cells, tasks, pools, config.adapt, cls_base=cls_frozen, device=device,
                        monitor=monitor, monitor_every=config.val_every)
        val_before, val_after = checks[0], checks[-1]
    else:
        val_before = validation_loss(model, cells.counts, rows, config, device)
        trained = adapt(model, cells, tasks, pools, config.adapt, cls_base=cls_frozen, device=device)
        val_after = validation_loss(model, cells.counts, rows, config, device)
    seconds = trained["seconds"]  # training alone, without the validation checks
    _log(f"validation loss before training (zero-shot): {val_before['loss']:.4f}")
    _log(f"trained {config.adapt.steps} steps in {seconds:.0f}s; validation loss after: {val_after['loss']:.4f}")
    curve = trained["monitor"]
    best_step = curve[best["index"]]["step"] if best else None

    settings = {
        "base_checkpoint": str(checkpoint),
        "targets": list(targets),
        "scope": config.scope,
        "rank": config.rank,
        "alpha": config.alpha,
        "adapt": asdict(config.adapt),
        "val_windows": config.val_windows,
        "val_seed": config.val_seed,
        "val_every": config.val_every,
        "source_line": str(split.source_line),
        "target_line": str(split.target_line),
        "train_genes": sorted(str(g) for g in split.train_genes),
        "val_genes": sorted(str(g) for g in split.val_genes),
        "n_train_controls": int(len(split.train_controls)),
        "n_val_controls": int(len(split.val_controls)),
    }
    adapter_path = out / "adapter.pt"
    save_adapter(adapter_path, model, {**settings, "step": config.adapt.steps})
    val = {"before": val_before, "after": val_after}
    best_path, val_best = None, None
    if best:
        best_path, val_best = out / "adapter_best.pt", checks[best["index"]]
        save_adapter_state(best_path, *best["state"], {**settings, "step": best_step})
        val["best"] = {"step": best_step, **val_best}
        (out / "val_curve.jsonl").write_text("".join(json.dumps(c) + "\n" for c in curve))
        _log(f"lowest validation loss {val_best['loss']:.4f} at step {best_step}")

    history = [
        {"step": i, "prompt": h["task"].prompt, "target": h["task"].target, "lr": h["lr"],
         **{k: h[k] for k in COMPONENTS}}
        for i, h in enumerate(trained["history"])
    ]
    (out / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    (out / "val.json").write_text(json.dumps(val, indent=1))
    cost = {k: trained[k] for k in ("seconds", "monitor_seconds", "peak_gpu_gb") if k in trained}
    summary = {"settings": settings, "cost": cost,
               "val_loss_before": val_before["loss"], "val_loss_after": val_after["loss"]}
    if best:
        summary |= {"best_step": best_step, "val_loss_best": val_best["loss"]}
    (out / "run.json").write_text(json.dumps(summary, indent=1))
    _log(f"wrote {out}")
    return FinetuneResult(model=model, adapter_path=adapter_path, val_before=val_before, val_after=val_after,
                          history=history, seconds=seconds, curve=curve, best_step=best_step, val_best=val_best,
                          best_adapter_path=best_path)


def _log(message: str) -> None:
    print(f"[cellline] {message}", flush=True)
