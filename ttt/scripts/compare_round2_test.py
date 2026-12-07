"""Read the exploratory round-2 test run once (PROTOCOL.md, "Exploratory test run"): TTT with both
round-2 changes (W = 100) on the 26 test doubles, against the registered test run's `shared_ttt`,
`shared` and the additive baseline, by the validation rules: median wMSE on `stack_genes`, T = 1,
diff-scored; the per-pair difference B minus A (positive: A is better) with a bootstrap 95% interval
for its median (10,000 resamples of pairs); wins with differences within 1% of B's value as ties.

Also the held-out check registered with it: the combination q + l s + m s_add, with l and m fitted
once on the 21 validation pairs and frozen here (`diagnose_shift.py` defines q, s and s_add), against
the additive baseline and against the additive shift shrunk by m0 (q + m0 s_add, m0 fitted the same
way), with the combination's STACK term removed (q + m s_add) as an ablation.

    uv run python scripts/compare_round2_test.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from stack_robustness.evaluation import EvalContext
from stack_robustness.stats import paired_summary
from diagnose_shift import shifts

ROOT = Path(__file__).resolve().parents[2]
REGISTERED = ROOT / "results/ttt/test_v2"
RUN = ROOT / "results/ttt/test_v2_round2/own_mean_shared_ttt"
OUT = ROOT / "results/ttt/test_v2_round2/comparison.md"
METRIC, PANEL, TIE = "wmse", "stack_genes", 0.01
L, M, M0 = 0.305, 0.852, 0.961  # fitted on the 21 validation pairs (PROTOCOL.md); never refitted on test
COMB = f"combination (l = {L}, m = {M})"
SHRUNK = f"shrunken additive (m0 = {M0})"
ABLATION = f"combination without STACK (l = 0, m = {M})"


def scores(folder: Path, model: str) -> pd.Series:
    s = pd.read_csv(folder / "scores.csv")
    s = s[(s["metric"] == METRIC) & (s["panel"] == PANEL) & (s["model"] == model)]
    return s.set_index("perturbation")["value"]


def combinations(ctx, panel, run: Path, arm: str) -> dict:
    """wMSE per pair of the frozen validation fits applied to a run's saved predictions."""
    out = {COMB: {}, SHRUNK: {}, ABLATION: {}}
    for pair in sorted(p.stem for p in (run / "pairs").glob("*.npz")):
        s, s_add, s_true, w = shifts(ctx, panel, run, arm, pair)
        out[COMB][pair] = np.sum(w * (L * s + M * s_add - s_true) ** 2)
        out[SHRUNK][pair] = np.sum(w * (M0 * s_add - s_true) ** 2)
        out[ABLATION][pair] = np.sum(w * (M * s_add - s_true) ** 2)
    return {k: pd.Series(v) for k, v in out.items()}


def main() -> None:
    ctx = EvalContext.load(ROOT / "data/processed/norman2019_eval.npz")
    panel = ctx.panels["stack_genes"]
    found = {
        "additive": scores(REGISTERED, "additive"),
        "shared": scores(REGISTERED, "shared_T1_diff"),
        "shared_ttt": scores(REGISTERED, "shared_ttt_T1_diff"),
        "both": scores(RUN, "shared_ttt_T1_diff"),
    }
    found.update(combinations(ctx, panel, RUN, "shared_ttt"))
    lines = ["# Exploratory round 2 on the test doubles (read once)\n",
             f"Median {METRIC} on `{PANEL}` (lower is better), T = 1, diff-scored. PROTOCOL.md, \"Exploratory test "
             "run\", fixes how these are read; the test doubles were scored before, so this is exploratory.\n",
             "| run | pairs | median |", "|---|---|---|"]
    lines += [f"| {k} | {len(v)} | {v.median():.5f} |" for k, v in found.items()]
    lines += ["\n## Paired differences\n",
              "B minus A per pair, so positive means A is better; bootstrap 95% interval for the median "
              f"(10,000 resamples); ties are differences within {TIE:.0%} of B's value.\n",
              "| A vs B | pairs | median | 95% interval | A better / tie / B better |", "|---|---|---|---|---|"]
    for a, b in [("both", "shared_ttt"), ("both", "shared"), ("shared_ttt", "shared"), ("both", "additive"),
                 (COMB, "additive"), (COMB, SHRUNK), (COMB, ABLATION), (SHRUNK, "additive"), (COMB, "both")]:
        pairs = found[a].index.intersection(found[b].index)
        d = found[b][pairs] - found[a][pairs]
        rel = d / found[b][pairs]
        s = paired_summary(d, n_boot=10000, seed=0)
        better, worse = int((rel > TIE).sum()), int((rel < -TIE).sum())
        lines.append(f"| {a} vs {b} | {s['n']} | {s['median']:+.5f} | [{s['ci_low']:+.5f}, {s['ci_high']:+.5f}] | "
                     f"{better} / {len(pairs) - better - worse} / {worse} |")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
