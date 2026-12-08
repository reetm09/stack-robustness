"""How the size and direction of each arm's predicted change compare with the additive and
the true change, on the 21 validation doubles (PROTOCOL.md, "Exploratory round 2").

Changes are measured from q, the profile of the query cells left unchanged (both orders, so
the mean of A's and B's profiles): s = prediction - q, s_add = additive - q = (dA + dB) / 2,
and s_true = truth - q. With each pair's wMSE gene weights w (summing to one):
- size: the w-weighted projection of s onto s_add, <s, s_add> / <s_add, s_add>;
- direction: the w-weighted cosine of s and s_true;
- best factor in hindsight: wMSE of q + c s with c chosen per pair on the truth;
- one factor for all pairs, fitted on the other 20 pairs (leave one pair out);
- q + l s + m s_add with l and m fitted on the other 20 pairs, against the additive (l = 0, m = 1).
Predictions are the diff-scored T = 1 profiles saved in each run's pairs/*.npz.

    uv run python scripts/diagnose_shift.py
    uv run python scripts/diagnose_shift.py --round2   # the round-2 runs, beside the registered shared_ttt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stack_robustness.evaluation import EvalContext
from stack_robustness.metrics import deg_weights

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "results/ttt/val_v2"
OUT = ROOT / "results/ttt/diagnostics/shift_size.md"
RUNS = {  # label -> (run folder, arm)
    "icl": (VAL / "shared_final_block_lr3e-4", "icl"),
    "shared": (VAL / "shared_all_cross_cell_lr3e-4", "shared"),
    "ttt": (VAL / "ttt_lr1e-4_steps250", "ttt"),
    "shared_ttt": (VAL / "ttt_lr3e-4_steps250", "shared_ttt"),
}
ROUND2 = ROOT / "results/ttt/val_v2_round2"
ROUND2_RUNS = {  # PROTOCOL.md, "Exploratory round 2"
    "shared": (VAL / "shared_all_cross_cell_lr3e-4", "shared"),
    "shared_ttt": (VAL / "ttt_lr3e-4_steps250", "shared_ttt"),
    "shared_ttt, Colab rerun": (ROUND2 / "registered_shared_ttt_colab", "shared_ttt"),
    "pseudobulk": (ROUND2 / "mean_shared_ttt", "shared_ttt"),
    "own tasks": (ROUND2 / "own_shared_ttt", "shared_ttt"),
    "both": (ROUND2 / "own_mean_shared_ttt", "shared_ttt"),
    "both, W = 300": (ROUND2 / "own_mean_shared_ttt_W300", "shared_ttt"),
    "both, W = 1000": (ROUND2 / "own_mean_shared_ttt_W1000", "shared_ttt"),
    "both, W = 300, 8 draws": (ROUND2 / "own_mean_shared_ttt_W300_draws8", "shared_ttt"),
    "both, W = 3000": (ROUND2 / "own_mean_shared_ttt_W3000", "shared_ttt"),
    "both, W = 10000": (ROUND2 / "own_mean_shared_ttt_W10000", "shared_ttt"),
    "both, W = 10000, lr 1e-3": (ROUND2 / "own_mean_shared_ttt_W10000_lr1e-3", "shared_ttt"),
    "both, random pairs": (ROUND2 / "own_mean_shared_ttt_random", "shared_ttt_random"),
    "shared, both": (ROUND2 / "shared_own_mean", "shared"),
    "shared, both + TTT, both": (ROUND2 / "shared_own_mean", "shared_ttt"),
}
TIE = 0.01


def shifts(ctx, panel, folder: Path, arm: str, pair: str):
    """(s, s_add, s_true, w) for one pair."""
    saved = np.load(folder / "pairs" / f"{pair}.npz")
    assert [str(g) for g in saved["genes"]] == panel, "saved genes differ from the panel"
    profiles = dict(zip((str(n) for n in saved["names"]), saved["values"].astype(float)))
    q = profiles["query"]
    w = deg_weights(ctx.de_vs_rest[pair].reindex(panel)["score"])
    return (profiles[f"{arm}_T1_diff"] - q, ctx.baselines["additive"].loc[pair, panel].to_numpy(float) - q,
            ctx.truth.loc[pair, panel].to_numpy(float) - q, w / w.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--round2", action="store_true", help="the round-2 runs; written to val_v2_round2/shift_size.md")
    round2 = parser.parse_args().round2
    runs, out = (ROUND2_RUNS, ROUND2 / "shift_size.md") if round2 else (RUNS, OUT)
    ctx = EvalContext.load(ROOT / "data/processed/norman2019_val_eval.npz")
    panel = ctx.panels["stack_genes"]
    lines = ["# Size and direction of the predicted change (21 validation doubles)\n",
             "Written by `ttt/scripts/diagnose_shift.py`; definitions in its docstring. Medians over pairs; "
             "wMSE on `stack_genes`, diff-scored, T = 1.\n",
             "| arm | wMSE | additive | size (projection on additive) | cosine with true change | "
             "best factor in hindsight: wMSE | one factor, left out: factor, wMSE | combination, left out: "
             "l, m, wMSE | combination better / tie / worse than additive |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, (folder, arm) in runs.items():
        pairs = sorted(p.stem for p in (folder / "pairs").glob("*.npz"))
        if len(pairs) < 21:  # a round-2 run not finished yet
            lines.append(f"| {label} | pending ({len(pairs)} of 21 pairs) |" + " |" * 7)
            continue
        data = {p: shifts(ctx, panel, folder, arm, p) for p in pairs}
        rows = []
        for p, (s, sa, st, w) in data.items():
            others = [data[o] for o in pairs if o != p]
            c = sum(np.sum(wo * so * sto) for so, _, sto, wo in others) / sum(np.sum(wo * so ** 2) for so, _, _, wo in others)
            gram = sum(np.stack([so, sao]) * wo @ np.stack([so, sao]).T for so, sao, _, wo in others)
            rhs = sum(np.stack([so, sao]) * wo @ sto for so, sao, sto, wo in others)
            lm = np.linalg.solve(gram, rhs)
            rows.append({"wmse": np.sum(w * (s - st) ** 2), "additive": np.sum(w * (sa - st) ** 2),
                         "size": np.sum(w * s * sa) / np.sum(w * sa ** 2),
                         "cosine": np.sum(w * s * st) / np.sqrt(np.sum(w * s ** 2) * np.sum(w * st ** 2)),
                         "hindsight": np.sum(w * st ** 2) - np.sum(w * s * st) ** 2 / np.sum(w * s ** 2),
                         "factor": c, "factored": np.sum(w * (c * s - st) ** 2),
                         "l": lm[0], "m": lm[1], "combined": np.sum(w * (lm[0] * s + lm[1] * sa - st) ** 2)})
        r = pd.DataFrame(rows)
        rel = (r["additive"] - r["combined"]) / r["additive"]
        med = r.median()
        lines.append(f"| {label} | {med.wmse:.5f} | {med.additive:.5f} | {med['size']:.2f} | {med.cosine:.2f} | "
                     f"{med.hindsight:.5f} | {med.factor:.2f}, {med.factored:.5f} | {med.l:.2f}, {med.m:.2f}, "
                     f"{med.combined:.5f} | {int((rel > TIE).sum())} / {int((rel.abs() <= TIE).sum())} / "
                     f"{int((rel < -TIE).sum())} |")
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
