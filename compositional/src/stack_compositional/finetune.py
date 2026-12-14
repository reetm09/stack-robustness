"""Fine-tuning STACK on the composition task for Experiment 2 (step 8, Q4; Q5 later).

In short: STACK already knows Norman's cell line (K562). What it was never trained on is our
*task*: its in-context training always used control cells as the query, while we give it cells
where gene B is already switched on and ask for A+B. Fine-tuning shows it the training pairs of an
S-gene seed in exactly that format, in both orders:
- prompt = A's cells, query = B's cells, target = A+B's cells;
- prompt = B's cells, query = A's cells, target = A+B's cells.
Every few hundred steps the model predicts the validation pairs and is graded by wMSE, the same
number we report (decision D3); the step with the best validation wMSE is the one we keep.

Technical details:
- Recipe (D2) = Study 1's (Soo, `origin/Soo:results/cellline/full/lora_40k/run.json`), which is
  `stack_ttt` unchanged: LoRA rank 8 / alpha 16 (`stack_ttt.lora`), STACK's post-training loss with
  the frozen base model as teacher (`stack_ttt.objective.ttt_loss`, via `stack_ttt.adapt._window_loss`),
  512-cell windows with 128 prompt cells, `reveal="prompt"`, f_CLS frozen, AdamW lr 3e-4, weight
  decay 0.01, cosine schedule with 10% warm-up. Scaled down to 2,000 steps (STEP8_PLAN.md).
- `train` mirrors `stack_ttt.adapt.adapt` step for step (same seeds, same random draws, same
  optimizer and schedule) and adds two hooks: `on_step` (e.g. Weights & Biases) and `on_check`
  (validation every `val_every` steps). `adapt` itself only returns the losses at the end. A test
  checks the two give identical histories. The Q5 consistency term will be added here later.
- Cells: every single gene's cells and the control cells are split 50/50 (`single_pools`, seed 0)
  over **all** singles + control, as in the S-all frozen run, so the "infer" cells are the same
  ones. Training windows draw prompt and query from the "adapt" half; predictions use "infer".
  Target cells are every cell of the training double. Validation and test doubles must never be
  loaded (`check_loaded`).
- Validation (`Validator`): `stack_run.predict_pairs` on the held-out pairs in both orders, scored
  with the split's halves context; median wMSE on the HVG panel for raw and diff, per order and
  averaged over the two orders. Step 0 has zero adapters, so it is frozen STACK.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CONTROL = "control"
SELECTION = dict(panel="hvg2000", metric="wmse")  # D3: median wMSE, HVG panel, halves truth


@dataclass(frozen=True)
class FinetuneConfig:
    scope: str = "final_block"  # or "all_cross_cell" (stack_ttt.lora.stack_targets)
    rank: int = 8
    alpha: float = 16.0
    steps: int = 2000
    val_every: int = 500
    lr: float = 3e-4
    weight_decay: float = 0.01
    schedule: str = "cosine"
    warmup: float = 0.1
    reveal: str = "prompt"
    train_cls: bool = False
    n_cells: int = 512
    n_kept: int = 128
    seed: int = 0

    def adapt_config(self):
        from stack_ttt.adapt import AdaptConfig

        return AdaptConfig(steps=self.steps, lr=self.lr, weight_decay=self.weight_decay, n_cells=self.n_cells,
                           n_kept=self.n_kept, train_cls=self.train_cls, seed=self.seed, schedule=self.schedule,
                           warmup=self.warmup, reveal=self.reveal)


# ---------------------------------------------------------------------------------------------
# Split and cells


def read_split(path) -> dict:
    """{"train": training doubles, "held": held-out doubles, "held_as": "val"|"test", "singles"}."""
    f = pd.read_csv(path)
    double = f["condition"].str.contains(r"\+", regex=True)
    held_as = sorted(set(f.loc[double & (f["split"] != "train"), "split"]))
    if len(held_as) != 1:
        raise ValueError(f"{path}: expected one held-out split label, found {held_as}")
    return {
        "train": f.loc[double & (f["split"] == "train"), "condition"].tolist(),
        "held": f.loc[double & (f["split"] == held_as[0]), "condition"].tolist(),
        "held_as": held_as[0],
        "singles": f.loc[~double & (f["condition"] != CONTROL), "condition"].tolist(),
    }


def conditions_to_load(split: dict) -> set:
    """Singles, control and the *training* doubles; never a held-out double."""
    return set(split["singles"]) | {CONTROL} | set(split["train"])


def check_loaded(condition, split: dict) -> None:
    """Raise unless the loaded doubles are exactly training doubles (no validation/test cells)."""
    loaded = {c for c in set(np.asarray(condition).tolist()) if "+" in c}
    leaked = loaded & set(split["held"])
    if leaked:
        raise ValueError(f"held-out ({split['held_as']}) double cells were loaded: {sorted(leaked)[:5]}")
    other = loaded - set(split["train"])
    if other:
        raise ValueError(f"doubles outside the training set were loaded: {sorted(other)[:5]}")
    missing = set(split["train"]) - loaded
    if missing:
        raise ValueError(f"training doubles with no cells: {sorted(missing)[:5]}")


def make_pools(condition, singles) -> dict:
    """adapt/infer halves of every single and of control (seed 0), as in the S-all frozen run."""
    from stack_ttt.norman import single_pools

    return single_pools(np.asarray(condition), sorted(set(singles)) + [CONTROL], seed=0)


def training_tasks(train_doubles) -> list:
    """Every training double in both orders (stack_ttt.tasks.shared_tasks, no null task)."""
    from stack_ttt.tasks import shared_tasks

    return shared_tasks(list(train_doubles), null=False)


def both_orders(pairs) -> list:
    return [q for p in pairs for q in (p, "+".join(p.split("+")[::-1]))]


# ---------------------------------------------------------------------------------------------
# Adapters


def add_adapters(model, config: FinetuneConfig) -> list:
    """Freeze `model` and add fresh LoRA adapters for `config.scope`; returns the target names."""
    from stack_ttt.lora import inject_lora, stack_targets

    targets = stack_targets(model, config.scope)
    inject_lora(model, targets, rank=config.rank, alpha=config.alpha)
    return targets


def save_adapter(path, model) -> None:
    import torch
    from stack_ttt.lora import adapter_state

    torch.save(adapter_state(model), path)


def load_adapter(path, model) -> None:
    """Load saved adapters into a model that already has them (`add_adapters`, same scope)."""
    import torch
    from stack_ttt.lora import load_adapter_state

    load_adapter_state(model, torch.load(path, map_location="cpu", weights_only=True))


# ---------------------------------------------------------------------------------------------
# Training


def train(model, cells, tasks, pools, config: FinetuneConfig, device="cpu", on_step=None, on_check=None,
          stop_at: int | None = None) -> dict:
    """Train the adapters (base frozen) on windows drawn from `tasks`; `stack_ttt.adapt.adapt` plus hooks.

    `stop_at` ends training early while keeping the learning-rate schedule of `config.steps`, so the
    final run reproduces the step chosen on validation exactly (same schedule, same draws).

    `on_check(model, step)` runs in eval mode, with torch's random state forked, before step 0,
    every `config.val_every` steps and after the last step (`stop_at` or `config.steps`), so it never changes the training run.
    `on_step(record)` gets each step's record (step, prompt, query, lr, loss components).
    Returns {"history", "checks", "seconds", "check_seconds", "peak_gpu_gb"?}.
    """
    import torch
    from stack_ttt import adapt as ttt_adapt
    from stack_ttt.lora import lora_modules

    a = config.adapt_config()
    torch.manual_seed(a.seed)  # before the reset, as in adapt: fresh adapters depend on the seed alone
    adapters = lora_modules(model)
    if not adapters:
        raise ValueError("the model has no LoRA adapters; call add_adapters first")
    for layer in adapters:
        layer.reset()
    params = [p for layer in adapters for p in (layer.lora_A, layer.lora_B)]
    model.cls.requires_grad_(a.train_cls)
    if a.train_cls:
        params += list(model.cls.parameters())
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    warmup_steps = round(a.warmup * a.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: ttt_adapt.lr_factor(s, a.steps, warmup_steps, a.schedule))
    rng = np.random.default_rng(a.seed)
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    history, checks, tic, check_seconds = [], [], time.time(), 0.0

    def check(step):
        nonlocal check_seconds
        start = time.time()
        model.eval()
        with torch.random.fork_rng(devices=ttt_adapt._devices(device)):
            checks.append({"step": step} | (on_check(model, step) or {}))
        model.train()
        check_seconds += time.time() - start

    last = a.steps if stop_at is None else stop_at
    if not 0 < last <= a.steps:
        raise ValueError(f"stop_at must be in 1..{a.steps}, got {stop_at}")
    model.train()
    for step in range(last):
        if on_check is not None and step % config.val_every == 0:
            check(step)
        task = tasks[rng.integers(len(tasks))]
        out = ttt_adapt._window_loss(model, cells, task, pools, a, rng, device)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad()
        out["loss"].backward()
        optimizer.step()
        scheduler.step()
        record = {"step": step, "prompt": task.prompt, "query": task.query, "lr": lr}
        record |= {k: out[k].detach().item() for k in ttt_adapt.COMPONENTS}
        history.append(record)
        if on_step is not None:
            on_step(record)
    if on_check is not None:
        check(last)
    model.eval()

    result = {"history": history, "checks": checks,
              "seconds": time.time() - tic - check_seconds, "check_seconds": check_seconds}
    if cuda:
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return result


# ---------------------------------------------------------------------------------------------
# Validation


def score_orders(ctx, preds: dict, held, model_prefix: str = "stack_finetuned") -> pd.DataFrame:
    """Long scores for each output (raw/diff/query) and order: "ab" = as listed, "ba" = reversed.

    The reversed order's rows are renamed back to the listed pair names so they meet the truth.
    Model names: f"{model_prefix}_{output}_{order}".
    """
    held = list(held)
    reverse = {"+".join(p.split("+")[::-1]): p for p in held}
    cols = list(ctx.truth.columns)
    named = {}
    for k, df in preds.items():
        named[f"{model_prefix}_{k}_ab"] = df.loc[held, cols]
        named[f"{model_prefix}_{k}_ba"] = df.loc[list(reverse)].rename(index=reverse).loc[held, cols]
    return ctx.score(named, perturbations=held)


def selection_numbers(scores: pd.DataFrame, model_prefix: str = "stack_finetuned") -> dict:
    """Median wMSE (HVG) per output and order, plus the mean of the two orders: "wmse_diff_ab" etc."""
    s = scores[(scores.panel == SELECTION["panel"]) & (scores.metric == SELECTION["metric"])]
    med = s.groupby("model")["value"].median()
    out = {}
    for k in ("raw", "diff", "query"):
        ab, ba = med.get(f"{model_prefix}_{k}_ab"), med.get(f"{model_prefix}_{k}_ba")
        if ab is None:
            continue
        out[f"wmse_{k}_ab"], out[f"wmse_{k}_ba"] = float(ab), float(ba)
        out[f"wmse_{k}"] = float((ab + ba) / 2)
    out["wmse_additive"] = float(med["additive"]) if "additive" in med else None
    return out


class Validator:
    """`on_check` for `train`: predict the held-out pairs in both orders, score, save the adapters.

    Writes `adapter_step{n}.pt` and appends the long scores (with a `step` column) to
    `val_scores.csv` in `out_dir`. Returns the selection numbers for that step.
    """

    def __init__(self, cells, pools, held, ctx, genelist_path, panel, out_dir, draws=2, batch_size=4,
                 save_adapters=True, log=print, **fakes):
        self.cells, self.pools, self.held, self.ctx = cells, pools, list(held), ctx
        self.genelist_path, self.panel, self.out = genelist_path, list(panel), Path(out_dir)
        self.draws, self.batch_size, self.save_adapters, self.log, self.fakes = draws, batch_size, save_adapters, log, fakes

    def __call__(self, model, step: int) -> dict:
        from .stack_run import predict_pairs

        orders = both_orders(self.held)
        self.log(f"check step {step}: predicting {len(self.held)} held-out pairs in both orders "
                 f"({len(orders)} predictions x {self.draws} draws)")
        tic = time.time()
        every = max(1, len(orders) // 4)

        def progress(message):
            i = int(message.split()[1].split("/")[0])
            if i % every == 0 or i == len(orders):
                self.log(f"  check step {step}: {message} ({time.time() - tic:.0f}s)")

        preds = predict_pairs(model, self.cells, self.pools, orders, self.genelist_path, self.panel,
                              num_steps=1, draws=self.draws, batch_size=self.batch_size, log=progress, **self.fakes)
        scores = score_orders(self.ctx, preds, self.held).assign(step=step)
        path = self.out / "val_scores.csv"
        scores.to_csv(path, mode="a", header=not path.exists(), index=False)
        if self.save_adapters:
            save_adapter(self.out / f"adapter_step{step}.pt", model)
        numbers = selection_numbers(scores)
        shown = [k for k in ("wmse_diff", "wmse_diff_ab", "wmse_diff_ba", "wmse_raw", "wmse_query", "wmse_additive")
                 if numbers.get(k) is not None]
        self.log(f"check step {step} done in {time.time() - tic:.0f}s; median val wMSE (hvg2000, halves): "
                 + ", ".join(f"{k.removeprefix('wmse_')} {numbers[k]:.4f}" for k in shown))
        return numbers


# ---------------------------------------------------------------------------------------------
# One run


def finetune(model, cells, split: dict, pools, config: FinetuneConfig, out_dir, device="cpu", validator=None,
             on_step=None, on_check_done=None, stop_at: int | None = None, log=print, log_every: int = 25) -> dict:
    """Add adapters, train on the split's training pairs, validate along the way, write the files:

    history.jsonl     one record per step (task, lr, loss components)
    val_curve.jsonl   one record per check (step + selection numbers)
    val_scores.csv    every check's long scores (written by the Validator)
    adapter_step{n}.pt  the adapters at each check
    run.json          settings, counts, cost
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check_loaded(cells.condition, split)
    tasks = training_tasks(split["train"])
    targets = add_adapters(model, config)
    log(f"{len(split['train'])} training pairs ({len(tasks)} tasks), {len(split['held'])} {split['held_as']} pairs; "
        f"scope {config.scope} ({len(targets)} layers)")

    def on_check(m, step):
        numbers = validator(m, step) if validator is not None else {}
        if on_check_done is not None:
            on_check_done(step, numbers)
        return numbers

    last = stop_at or config.steps
    recent, clock = [], {"t": time.time(), "train": 0.0}

    def step_hook(r):
        now = time.time()
        clock["train"] += now - clock["t"]
        clock["t"] = now
        recent.append(r)
        if on_step is not None:
            on_step(r)
        if (r["step"] + 1) % log_every == 0 or r["step"] + 1 == last:
            mean = {k: float(np.mean([x[k] for x in recent])) for k in ("loss", "mmd_loss", "recon_loss", "sw_loss")}
            per_step = clock["train"] / (r["step"] + 1)
            log(f"step {r['step'] + 1}/{last}: loss {mean['loss']:.4f} (energy {mean['mmd_loss']:.4f}, "
                f"recon {mean['recon_loss']:.4f}, sw {mean['sw_loss']:.4f}) lr {r['lr']:.2e}; "
                f"{per_step:.2f}s/step, training ETA {per_step * (last - r['step'] - 1) / 60:.1f} min "
                f"(+ checks); last task {r['prompt']}->{r['query']}")
            recent.clear()

    def on_check_timed(m, step):
        out = on_check(m, step)
        clock["t"] = time.time()  # check time is not training time
        return out

    result = train(model, cells, tasks, pools, config, device=device, on_step=step_hook, on_check=on_check_timed,
                   stop_at=stop_at)
    (out / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in result["history"]))
    (out / "val_curve.jsonl").write_text("".join(json.dumps(c) + "\n" for c in result["checks"]))
    summary = {
        "config": asdict(config), "targets": list(targets),
        "n_train_pairs": len(split["train"]), "n_tasks": len(tasks), "n_held": len(split["held"]),
        "held_as": split["held_as"], "stop_at": stop_at,
        "cost": {k: result[k] for k in ("seconds", "check_seconds", "peak_gpu_gb") if k in result},
        "checks": result["checks"],
    }
    (out / "run.json").write_text(json.dumps(summary, indent=1))
    log(f"trained {stop_at or config.steps} steps in {result['seconds']:.0f}s (+{result['check_seconds']:.0f}s checks); wrote {out}")
    return result
