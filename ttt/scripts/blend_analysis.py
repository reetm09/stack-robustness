"""Exploratory, on the 21 validation doubles, after the round-2 results (PROTOCOL.md, "A post-hoc
finding"): does the part of STACK's predicted change that the additive baseline does not explain
point the way the truth departs from additivity?

With q, s, s_add and s_true as in `diagnose_shift.py` and the pair's wMSE gene weights w:
- r_true = s_true - s_add, how the truth departs from the additive baseline;
- r_stack = s - b s_add, with b the w-weighted projection of s on s_add: STACK's change, minus the
  part the additive baseline already gives;
- interaction cosine: the w-weighted cosine of r_stack and r_true. Noise shared through the single
  cells enters r_true with a minus sign (the additive baseline adds it) and s with a plus sign, so it
  pushes this cosine down, not up;
- the left-out blend q + l s + m s_add (l, m fitted on the other 20 pairs) against the additive
  baseline: its gain per pair, how that gain tracks the additive baseline's own error (Spearman), and
  the same comparison in unweighted MSE.

    uv run python scripts/blend_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diagnose_shift import ROUND2_RUNS, shifts
from stack_robustness.evaluation import EvalContext
from stack_robustness.stats import paired_summary

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ttt/val_v2_round2/blend.md"
LABELS = ["shared", "shared_ttt", "shared_ttt, Colab rerun", "pseudobulk", "own tasks", "both", "both, W = 300",
          "both, W = 1000", "both, W = 300, 8 draws", "both, random pairs", "shared, both", "shared, both + TTT, both"]


def wcos(x, y, w):
    return np.sum(w * x * y) / np.sqrt(np.sum(w * x ** 2) * np.sum(w * y ** 2))


def main() -> None:
    ctx = EvalContext.load(ROOT / "data/processed/norman2019_val_eval.npz")
    panel = ctx.panels["stack_genes"]
    lines = ["# Does STACK's extra change track the departure from additivity? (21 validation doubles)\n",
             "Written by `ttt/scripts/blend_analysis.py`; definitions in its docstring. Exploratory and post hoc. "
             "Medians over pairs; the blend's weights are fitted with each pair left out. Gains are the additive "
             "baseline's error minus the blend's, so positive favours the blend; intervals are bootstrap 95% "
             "(10,000 resamples of pairs).\n",
             "| run | interaction cosine: median, pairs above 0 | blend gain in wMSE: median [interval] | "
             "Spearman of gain with additive error | blend gain in unweighted MSE: median [interval] |",
             "|---|---|---|---|---|"]
    for label in LABELS:
        folder, arm = ROUND2_RUNS[label]
        pairs = sorted(p.stem for p in (folder / "pairs").glob("*.npz"))
        if len(pairs) < 21:
            lines.append(f"| {label} | pending | | | |")
            continue
        data = {p: shifts(ctx, panel, folder, arm, p) for p in pairs}
        rows = {}
        for p, (s, sa, st, w) in data.items():
            b = np.sum(w * s * sa) / np.sum(w * sa ** 2)
            others = [data[o] for o in pairs if o != p]
            gram = sum(np.stack([so, sao]) * wo @ np.stack([so, sao]).T for so, sao, _, wo in others)
            rhs = sum(np.stack([so, sao]) * wo @ sto for so, sao, sto, wo in others)
            l, m = np.linalg.solve(gram, rhs)
            blend = l * s + m * sa
            rows[p] = {"cos": wcos(s - b * sa, st - sa, w),
                       "add_w": np.sum(w * (sa - st) ** 2), "blend_w": np.sum(w * (blend - st) ** 2),
                       "add_u": np.mean((sa - st) ** 2), "blend_u": np.mean((blend - st) ** 2)}
        r = pd.DataFrame(rows).T
        gain_w, gain_u = r["add_w"] - r["blend_w"], r["add_u"] - r["blend_u"]
        sw, su = paired_summary(gain_w, n_boot=10000, seed=0), paired_summary(gain_u, n_boot=10000, seed=0)
        rho = spearmanr(r["add_w"], gain_w / r["add_w"]).statistic
        lines.append(f"| {label} | {r['cos'].median():+.3f}, {int((r['cos'] > 0).sum())} of {len(r)} | "
                     f"{sw['median']:+.5f} [{sw['ci_low']:+.5f}, {sw['ci_high']:+.5f}] | {rho:+.2f} | "
                     f"{su['median']:+.6f} [{su['ci_low']:+.6f}, {su['ci_high']:+.6f}] |")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
