"""Score fine-tuned STACK's saved test predictions into each S-gene seed's scores.csv (CPU; step 8, item 2).

In short: each final fine-tuning run (`cluster/s_gene.sh final`, PROTOCOL.md settings) saved its
test-pair predictions in both orders. This grades them like every other model and adds them to
`results/compositional/s_gene_seed{k}/scores.csv`. Four rows, named like `score_stack.py`'s:
- `stack_finetuned`: the PROTOCOL output. "diff", pair in its listed order (A prompts, B is the query).
- `stack_finetuned_ba`: the same, order swapped.
- `stack_finetuned_both`: the mean of the two orders (`combine.symmetric`).
- `stack_finetuned_raw`: the generated cells as they are, listed order.

    cd stack-robustness            # repo root
    python compositional/scripts/score_finetuned.py              # every seed with a finished run
    python compositional/scripts/score_finetuned.py --seed 0 --seed 1

Seeds without `finetuned.npz` are skipped with a message (their tables then average fewer seeds).
Input: `results/compositional/stack/finetune/final/s_gene_seed{k}_<scope>_stop<n>/finetuned.npz`.
Merge and archive as in `score_stack.py`: only these four models' rows are replaced.
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("score_stack", HERE / "score_stack.py")
score_stack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_stack)

ROOT, PROC, RESULTS = score_stack.ROOT, score_stack.PROC, score_stack.RESULTS
RUN_NAME = "s_gene_seed{k}_all_cross_cell_stop2000"  # PROTOCOL.md: scope all_cross_cell, stop at 2000
RENAME = {"stack_frozen": "stack_finetuned", "stack_frozen_ba": "stack_finetuned_ba",
          "stack_both": "stack_finetuned_both", "stack_frozen_raw": "stack_finetuned_raw"}
MODELS = tuple(RENAME.values())


def finetuned_models(pairs: dict, held: list, genes: list) -> dict:
    """The four fine-tuned rows (held pairs x genes) from saved pair predictions {"raw", "diff", ...}."""
    return {RENAME[k]: v for k, v in score_stack.stack_models(pairs, held, genes).items()}


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace every row of MODELS in `old` with `new`; keep the rest."""
    keep = old[~old["model"].isin(MODELS)]
    return pd.concat([keep, new[old.columns]], ignore_index=True)


def score_seed(k: int, run_path: Path) -> pd.DataFrame:
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.combine import residual_pearson_scores
    from stack_compositional.stack_run import load_run

    split = f"s_gene_seed{k}"
    run = load_run(run_path)
    if run["meta"].get("split") != split:
        raise ValueError(f"{run_path} is for split {run['meta'].get('split')!r}, expected {split!r}")
    frames = []
    for mode in ("halves", "all"):
        ctx = EvalContext.load(PROC / f"{split}_{mode}.npz")
        preds = finetuned_models(run["pairs"], list(ctx.truth.index), list(ctx.truth.columns))
        sc = ctx.score(preds)
        rp = residual_pearson_scores(ctx, preds)
        frames += [sc[sc["model"].isin(MODELS)].assign(truth=mode), rp[rp["model"].isin(MODELS)].assign(truth=mode)]
    path = RESULTS / split / "scores.csv"
    merged = merge(pd.read_csv(path), pd.concat(frames, ignore_index=True))
    merged.to_csv(path, index=False)
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, action="append", help="default: 0-4, skipping seeds without a run")
    args = p.parse_args()
    from stack_compositional.report import archive_snapshot

    todo = []
    for k in args.seed if args.seed is not None else range(5):
        run_path = RESULTS / "stack/finetune/final" / RUN_NAME.format(k=k) / "finetuned.npz"
        if run_path.exists():
            todo.append((k, run_path))
        else:
            print(f"skip seed {k}: no {run_path.relative_to(ROOT)}")
    if not todo:
        raise SystemExit("no finished fine-tuning runs found")
    print(f"archived the current scores first: {archive_snapshot(RESULTS, note='before score_finetuned.py')}")
    for k, run_path in todo:
        merged = score_seed(k, run_path)
        sel = merged[(merged.panel == "hvg2000") & (merged.truth == "halves") & (merged.metric == "wmse")]
        med = sel.groupby("model")["value"].median().sort_values()
        n = sel.loc[sel.model == "stack_finetuned", "perturbation"].nunique()
        print(f"== s_gene_seed{k}: {n} test pairs; median wMSE (hvg2000, halves)\n{med.round(4).to_string()}\n")


if __name__ == "__main__":
    main()
