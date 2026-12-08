"""Read the third test run once (PROTOCOL.md, "Third read of the test pairs"): TTT with both round-2
changes at W = 10000 on the 26 test doubles, against the registered test run's `shared_ttt` and
`shared`, the second read (W = 100) and the additive baseline, by the validation rules: median wMSE
on `stack_genes`, T = 1, diff-scored; the per-pair difference B minus A (positive: A is better) with
a bootstrap 95% interval for its median (10,000 resamples of pairs); wins with differences within 1%
of B's value as ties, and strict wins beside them.

The folders are arguments so that the code can be checked on the validation runs, where it must
reproduce `compare_round2.py`, without reading any test predictions:

    uv run python scripts/compare_round2_test_W10000.py               # the test read, once
    uv run python scripts/compare_round2_test_W10000.py --check-on-val --out CHECK.md
"""

import argparse
from pathlib import Path

import pandas as pd

from stack_robustness.stats import paired_summary

ROOT = Path(__file__).resolve().parents[2]
TEST = {"registered": ROOT / "results/ttt/test_v2", "shared": ROOT / "results/ttt/test_v2",
        "W = 100": ROOT / "results/ttt/test_v2_round2/own_mean_shared_ttt",
        "W = 10000": ROOT / "results/ttt/test_v2_round2/own_mean_shared_ttt_W10000"}
VAL = {"registered": ROOT / "results/ttt/val_v2/ttt_lr3e-4_steps250",
       "shared": ROOT / "results/ttt/val_v2/shared_all_cross_cell_lr3e-4",
       "W = 100": ROOT / "results/ttt/val_v2_round2/own_mean_shared_ttt",
       "W = 10000": ROOT / "results/ttt/val_v2_round2/own_mean_shared_ttt_W10000"}
METRIC, PANEL, TIE = "wmse", "stack_genes", 0.01
COMPARISONS = [("W = 10000", "shared_ttt"), ("W = 10000", "W = 100"), ("W = 10000", "shared"),
               ("W = 10000", "additive"), ("W = 100", "shared_ttt")]


def scores(folder: Path, model: str) -> pd.Series:
    s = pd.read_csv(folder / "scores.csv")
    s = s[(s["metric"] == METRIC) & (s["panel"] == PANEL) & (s["model"] == model)]
    assert len(s), f"no {model} scores in {folder}"
    return s.set_index("perturbation")["value"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check-on-val", action="store_true", help="read the validation runs instead")
    parser.add_argument("--out", type=Path, default=ROOT / "results/ttt/test_v2_round2/comparison_W10000.md")
    args = parser.parse_args()
    where = VAL if args.check_on_val else TEST
    found = {
        "additive": scores(where["registered"], "additive"),
        "shared": scores(where["shared"], "shared_T1_diff"),
        "shared_ttt": scores(where["registered"], "shared_ttt_T1_diff"),
        "W = 100": scores(where["W = 100"], "shared_ttt_T1_diff"),
        "W = 10000": scores(where["W = 10000"], "shared_ttt_T1_diff"),
    }
    split = "validation (code check)" if args.check_on_val else "test"
    lines = [f"# Third read: TTT with both round-2 changes at W = 10000 on the {split} doubles\n",
             f"Median {METRIC} on `{PANEL}` (lower is better), T = 1, diff-scored. PROTOCOL.md, \"Third read of the "
             "test pairs\", fixes how these are read; the test doubles were scored twice before, so this is "
             "exploratory.\n",
             "| run | pairs | median |", "|---|---|---|"]
    lines += [f"| {k} | {len(v)} | {v.median():.5f} |" for k, v in found.items()]
    lines += ["\n## Paired differences\n",
              "B minus A per pair, so positive means A is better; bootstrap 95% interval for the median "
              f"(10,000 resamples); ties are differences within {TIE:.0%} of B's value; strict wins count every "
              "pair where A's wMSE is lower.\n",
              "| A vs B | pairs | median | 95% interval | A better / tie / B better | A lower (strict) |",
              "|---|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        pairs = found[a].index.intersection(found[b].index)
        d = found[b][pairs] - found[a][pairs]
        rel = d / found[b][pairs]
        s = paired_summary(d, n_boot=10000, seed=0)
        better, worse = int((rel > TIE).sum()), int((rel < -TIE).sum())
        lines.append(f"| {a} vs {b} | {s['n']} | {s['median']:+.5f} | [{s['ci_low']:+.5f}, {s['ci_high']:+.5f}] | "
                     f"{better} / {len(pairs) - better - worse} / {worse} | {int((d > 0).sum())} of {len(pairs)} |")
    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
