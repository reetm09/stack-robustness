"""Predict one stage's knockdowns in the target line with frozen or fine-tuned STACK (Study 1).

For each gene g of a stage, STACK gets g's source-line cells as the prompt and target-line
control cells as the query, and generates the query cells as if g were knocked down. The
mean log-normalized profile of the generated cells is the prediction. Generation is
stack_ttt.predict.generate (arc-stack's own in-context generation) and profiles are
stack_ttt.predict.mean_log_profile, the scale of the shared scorer
(stack_robustness.evaluation.EvalContext). Prediction never reads g's target-line cells.

Every gene starts from the same query cells with the same seeds, and so does every model,
so profiles of different genes and of frozen and fine-tuned STACK are paired.

Profiles per gene, each the median over draws:
  raw   the generated cells
  diff  the query cells' observed profile plus generated(prompt g) minus generated(control
        prompt), with seeds paired: the synthetic control of the adaptation experiment
        (Andrew's Appendix B, Eq. 5), with source-line controls of the same stage as the
        control prompt. It cancels shifts STACK makes whatever the prompt.
and once per stage:
  query    the query cells' observed profile (the "query cells unchanged" reference)
  control  the profile generated from the control prompt

Which profile Study 1 scores, the gene panel and the number of draws are team decisions;
the defaults (T = 1, 2 draws) are the adaptation experiment's.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from stack_ttt.predict import generate, mean_log_profile

from .split import _rng
from .tasks import StageCells, check_stage

FORMAT = "stack-cellline-predictions/1"


@dataclass(frozen=True)
class PredictConfig:
    num_steps: int = 1  # T, STACK's generation steps
    draws: int = 2  # generations per gene, each with its own seed; profiles take the median
    n_query: int = 384  # target-line control cells every gene starts from (the same cells for every gene)
    control_prompt: bool = True  # also generate from source-line controls, for the "diff" profile
    batch_size: int = 8  # windows per forward pass
    seed: int = 0


@dataclass
class Predictions:
    raw: pd.DataFrame  # genes x panel
    diff: Optional[pd.DataFrame]  # genes x panel, None without a control prompt
    query: pd.Series  # panel
    control: Optional[pd.Series]  # panel, None without a control prompt
    query_rows: np.ndarray  # the rows of StageCells used as query cells
    settings: dict


def _seeds(config: PredictConfig) -> list:
    return [int(s) for s in np.random.SeedSequence(config.seed).generate_state(config.draws)]


def query_rows(cells: StageCells, config: PredictConfig) -> np.ndarray:
    """The query cells every gene starts from: n_query of the stage's target-line controls,
    chosen by the seed alone."""
    pool = np.sort(np.asarray(cells.query_controls, dtype=int))
    n = min(config.n_query, len(pool))
    return np.sort(_rng(config.seed, "query").choice(pool, size=n, replace=False))


def predict_stage(model, cells: StageCells, genelist_path, config: PredictConfig = PredictConfig(), panel=None,
                  genes=None, log=print) -> Predictions:
    """Profiles for `genes` (default: every gene of the stage) on `panel` (default: STACK's
    vocabulary). `model` must be frozen, as stack_cellline.artifact.load_finetuned returns it,
    so that the two arms run in the same numerical state. `genelist_path` is STACK's vocabulary
    file, which arc-stack's generation reads."""
    check_stage(cells)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("the model has trainable parameters; load it with load_finetuned, which freezes it")
    model.eval()
    genes = sorted(cells.inputs) if genes is None else list(genes)
    missing = set(genes) - set(cells.inputs)
    if missing:
        raise ValueError(f"genes not in this stage: {sorted(missing)[:5]}")
    panel = list(cells.genes) if panel is None else list(panel)
    seeds = _seeds(config)
    rows = query_rows(cells, config)
    q_counts, q_library = cells.counts[rows], cells.library[rows]

    def profile(prompt_rows, seed):
        generated = generate(model, cells.counts[prompt_rows], q_counts, cells.genes, genelist_path,
                             num_steps=config.num_steps, seed=seed, batch_size=config.batch_size)
        # Generated cells take the library sizes of the query cells they came from.
        return mean_log_profile(generated, q_library, cells.genes, panel)

    tic = time.time()
    observed = mean_log_profile(q_counts, q_library, cells.genes, panel)
    raw, diff = {}, {}
    with torch.no_grad():
        controls = [profile(cells.source_controls, s) for s in seeds] if config.control_prompt else None
        every = max(1, len(genes) // 20)
        for i, gene in enumerate(genes, 1):
            draws = [profile(cells.inputs[gene], s) for s in seeds]
            raw[gene] = pd.concat(draws, axis=1).median(axis=1)
            if controls is not None:
                diff[gene] = pd.concat([observed + d - c for d, c in zip(draws, controls)], axis=1).median(axis=1)
            if i % every == 0 or i == len(genes):
                log(f"[cellline] predicted {i}/{len(genes)} genes in {time.time() - tic:.0f}s")

    def frame(profiles):
        return pd.DataFrame.from_dict(profiles, orient="index")[panel] if profiles else None

    settings = {
        **asdict(config),
        "seeds": seeds,
        "stage": cells.stage,
        "source_line": cells.source_line,
        "target_line": cells.target_line,
        "genes": len(genes),
        "panel": len(panel),
        "query_cells": int(len(rows)),
        "control_prompt_cells": int(len(cells.source_controls)) if config.control_prompt else 0,
        "seconds": time.time() - tic,
    }
    return Predictions(
        raw=frame(raw),
        diff=frame(diff),
        query=observed,
        control=pd.concat(controls, axis=1).median(axis=1) if controls else None,
        query_rows=rows,
        settings=settings,
    )


def save_predictions(path, predictions: Predictions) -> None:
    """A compressed .npz, read without pickle by load_predictions. Profiles are stored as
    float32."""
    p = predictions
    arrays = {
        "format": np.array(FORMAT),
        "settings": np.array(json.dumps(p.settings)),
        "genes": np.array(list(p.raw.index), dtype=str),
        "panel": np.array(list(p.raw.columns), dtype=str),
        "raw": p.raw.to_numpy(dtype=np.float32),
        "query": p.query[p.raw.columns].to_numpy(dtype=np.float32),
        "query_rows": np.asarray(p.query_rows, dtype=np.int64),
    }
    if p.diff is not None:
        arrays |= {"diff": p.diff.to_numpy(dtype=np.float32), "control": p.control[p.raw.columns].to_numpy(dtype=np.float32)}
    np.savez_compressed(path, **arrays)


def load_predictions(path) -> Predictions:
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file")
        genes, panel = [str(g) for g in z["genes"]], [str(g) for g in z["panel"]]

        def frame(key):
            return pd.DataFrame(z[key].astype(float), index=genes, columns=panel) if key in z else None

        def series(key):
            return pd.Series(z[key].astype(float), index=panel) if key in z else None

        return Predictions(raw=frame("raw"), diff=frame("diff"), query=series("query"), control=series("control"),
                           query_rows=z["query_rows"], settings=json.loads(str(z["settings"])))


def _arms(values) -> dict:
    """name -> adapter path, or None for frozen STACK. Each value is "frozen" or NAME=ADAPTER."""
    arms = {}
    for value in values:
        name, _, path = value.partition("=")
        if name in arms:
            raise ValueError(f"arm {name!r} given twice")
        if name == "frozen" and path:
            raise ValueError("the frozen arm takes no adapter")
        if name != "frozen" and not path:
            raise ValueError(f"arm {value!r}: give NAME=ADAPTER, or frozen")
        arms[name] = Path(path) if path else None
    return arms


def main(argv=None) -> dict:
    from .artifact import load_finetuned
    from .run import add_data_arguments, read_vocabulary, subset_of
    from .xatlas import STAGES, load_stage

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_arguments(p, test_genes=True)
    p.add_argument("--stage", default="val", choices=STAGES,
                   help="whose genes to predict; use test only for the final scoring (default: val)")
    p.add_argument("--arm", nargs="+", required=True,
                   help="models to predict with: frozen (released STACK) and/or NAME=ADAPTER (an adapter.pt)")
    g = p.add_argument_group("prediction (defaults: stack_cellline.predict.PredictConfig)")
    g.add_argument("--num-steps", type=int, default=1, help="STACK's generation steps T")
    g.add_argument("--draws", type=int, default=2)
    g.add_argument("--n-query", type=int, default=384, help="target-line control cells every gene starts from")
    g.add_argument("--no-control-prompt", action="store_true", help="skip the control-prompt generation and diff")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    args = p.parse_args(argv)
    arms = _arms(args.arm)

    vocab, gene_metadata, aliases = read_vocabulary(args)
    subset = subset_of(args)
    if args.stage == "test":
        print("[cellline] stage test: for the final scoring only, never for choosing settings", flush=True)
    loaded = load_stage(args.obs, args.split, args.data, gene_metadata, vocab, args.source_line, args.target_line,
                        args.stage, subset, aliases=aliases, plan_only=args.plan_only)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"subset": asdict(subset), "aliases": len(aliases or {}), **loaded["report"]}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    if args.plan_only:
        return plan

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = PredictConfig(num_steps=args.num_steps, draws=args.draws, n_query=args.n_query,
                           control_prompt=not args.no_control_prompt, batch_size=args.batch_size, seed=args.seed)
    cells, cell_ids = loaded["cells"], loaded["plan"]["cell_id"].to_numpy(dtype=str)
    done = {}
    for name, adapter in arms.items():
        print(f"[cellline] arm {name}: {'released STACK' if adapter is None else adapter}", flush=True)
        model = load_finetuned(args.checkpoint, adapter, device=device)
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        predictions = predict_stage(model, cells, args.vocab, config)
        save_predictions(args.out / f"predictions_{name}.npz", predictions)
        done[name] = {"adapter": None if adapter is None else str(adapter), "seconds": predictions.settings["seconds"]}
        if str(device).startswith("cuda"):
            done[name]["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        del model
    summary = {
        "stage": args.stage,
        "arms": done,
        "settings": {k: v for k, v in predictions.settings.items() if k != "seconds"},
        "query_cells": sorted(cell_ids[predictions.query_rows].tolist()),
    }
    (args.out / "predict.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[cellline] wrote {args.out}", flush=True)
    return summary


if __name__ == "__main__":
    main()
