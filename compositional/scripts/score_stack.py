"""Score frozen STACK's saved predictions into each split's scores.csv (CPU; item 8b).

In short: the GPU runs (`s_all.sh`) saved STACK's predictions for every pair in both orders. This
grades them the same way as the CPU baselines and adds them to `results/compositional/<split>/scores.csv`,
so `make_table.py` can show them. Four rows are added:
- `stack_frozen`: the main STACK row. "diff" output, pair in its listed order (A prompts, B is the
  query). Fixed in advance as the main output (decision D3).
- `stack_frozen_ba`: the same, with the order swapped (B prompts, A is the query). For Q2/Q3.
- `stack_both`: the average of the two orders' predictions (`combine.symmetric`).
- `stack_frozen_raw`: the generated cells as they are, listed order (D3: reported alongside).

    cd stack-robustness            # repo root
    python compositional/scripts/score_stack.py                  # s_all and s_shared
    python compositional/scripts/score_stack.py --split s_all

Technical details:
- Input: `results/compositional/stack/<split>/frozen.npz` (`stack_run.save_run` format; pairs raw/diff,
  indexed "A+B" and "B+A").
- Graded with `EvalContext.score` and `combine.residual_pearson_scores`, against the halves and the
  all-cells contexts (`data/processed/compositional/<split>_{halves,all}.npz`), with a `truth` column.
- Merge: rows of these four models (every metric) are replaced; everything else in scores.csv is
  kept. Re-running gives the same file.
- Before writing, the current scores are snapshotted to `results/compositional/archive/<fingerprint>/`
  (`report.archive_snapshot`), so no earlier version is lost.
- The run's own `stack/<split>/scores.csv` (from `--score`) used other names and is left as it is.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
PROC = ROOT / "data/processed/compositional"
RESULTS = ROOT / "results/compositional"
MODELS = ("stack_frozen", "stack_frozen_ba", "stack_both", "stack_frozen_raw")


def stack_models(pairs: dict, held: list, genes: list) -> dict:
    """The four scored models (held pairs x genes) from saved pair predictions {"raw", "diff", ...}."""
    from stack_compositional.combine import flip, symmetric

    diff, raw = pairs["diff"], pairs["raw"]
    missing = [p for p in held if p not in diff.index or flip(p) not in diff.index]
    if missing:
        raise ValueError(f"no prediction in both orders for {len(missing)} pairs, e.g. {missing[:3]}")
    ab = diff.loc[held, genes]
    ba = diff.loc[[flip(p) for p in held], genes].rename(index={flip(p): p for p in held})
    return {
        "stack_frozen": ab,
        "stack_frozen_ba": ba,
        "stack_both": symmetric(ab, ba),
        "stack_frozen_raw": raw.loc[held, genes],
    }


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace every row of MODELS in `old` with `new`; keep the rest."""
    keep = old[~old["model"].isin(MODELS)]
    return pd.concat([keep, new[old.columns]], ignore_index=True)


def score_split(split: str) -> pd.DataFrame:
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.combine import residual_pearson_scores
    from stack_compositional.stack_run import load_run

    run = load_run(RESULTS / "stack" / split / "frozen.npz")
    frames = []
    for mode in ("halves", "all"):
        ctx = EvalContext.load(PROC / f"{split}_{mode}.npz")
        held = list(ctx.truth.index)
        preds = stack_models(run["pairs"], held, list(ctx.truth.columns))
        sc = ctx.score(preds)
        rp = residual_pearson_scores(ctx, preds)
        frames += [sc[sc["model"].isin(MODELS)].assign(truth=mode), rp[rp["model"].isin(MODELS)].assign(truth=mode)]
    new = pd.concat(frames, ignore_index=True)
    path = RESULTS / split / "scores.csv"
    merged = merge(pd.read_csv(path), new)
    merged.to_csv(path, index=False)
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", action="append", help="s_all and/or s_shared (default: both)")
    args = p.parse_args()
    from stack_compositional.report import archive_snapshot

    print(f"archived the current scores first: {archive_snapshot(RESULTS, note='before score_stack.py')}")
    for split in args.split or ["s_all", "s_shared"]:
        merged = score_split(split)
        med = (merged[(merged.panel == "hvg2000") & (merged.truth == "halves") & (merged.metric == "wmse")]
               .groupby("model")["value"].median().sort_values())
        n = merged.loc[merged.model == "stack_frozen", "perturbation"].nunique()
        print(f"== {split}: {n} pairs; median wMSE (hvg2000, halves)\n{med.round(4).to_string()}\n")


if __name__ == "__main__":
    main()
