"""Compare exploratory round 2 (PROTOCOL.md, "Exploratory round 2: training on the average
profile") with the registered validation runs, by the rules fixed there before any result:
median wMSE on `stack_genes`, T = 1 (diff-scored, with the raw prediction beside it); the
per-pair difference B minus A (positive: A is better) with a bootstrap 95% interval for its
median (10,000 resamples of pairs); and wins out of the pairs, with differences within 1% of
B's value counted as ties. Runs not yet finished are marked "pending".

    uv run python scripts/compare_round2.py
"""

from pathlib import Path

import pandas as pd

from stack_robustness.stats import paired_summary

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "results/ttt/val_v2"
OUT = ROOT / "results/ttt/val_v2_round2"
METRIC, PANEL, TIE = "wmse", "stack_genes", 0.01

RUNS = {  # label -> (run folder, model as scores.csv names it)
    "additive": (VAL / "ttt_lr3e-4_steps250", "additive"),
    "shared": (VAL / "shared_all_cross_cell_lr3e-4", "shared_T1_diff"),
    "shared_ttt": (VAL / "ttt_lr3e-4_steps250", "shared_ttt_T1_diff"),
    "shared_ttt, Colab rerun": (OUT / "registered_shared_ttt_colab", "shared_ttt_T1_diff"),
    "pseudobulk": (OUT / "mean_shared_ttt", "shared_ttt_T1_diff"),
    "own tasks": (OUT / "own_shared_ttt", "shared_ttt_T1_diff"),
    "both": (OUT / "own_mean_shared_ttt", "shared_ttt_T1_diff"),
    "both, random pairs": (OUT / "own_mean_shared_ttt_random", "shared_ttt_random_T1_diff"),
    "both, W = 300": (OUT / "own_mean_shared_ttt_W300", "shared_ttt_T1_diff"),
    "both, W = 1000": (OUT / "own_mean_shared_ttt_W1000", "shared_ttt_T1_diff"),
    "both, W = 300, 8 draws": (OUT / "own_mean_shared_ttt_W300_draws8", "shared_ttt_T1_diff"),
    "both, W = 3000": (OUT / "own_mean_shared_ttt_W3000", "shared_ttt_T1_diff"),
    "both, W = 10000": (OUT / "own_mean_shared_ttt_W10000", "shared_ttt_T1_diff"),
    "both, W = 10000, lr 1e-3": (OUT / "own_mean_shared_ttt_W10000_lr1e-3", "shared_ttt_T1_diff"),
    "shared, both": (OUT / "shared_own_mean", "shared_T1_diff"),
    "shared, both + TTT, both": (OUT / "shared_own_mean", "shared_ttt_T1_diff"),
    "shared_ttt (raw)": (VAL / "ttt_lr3e-4_steps250", "shared_ttt_T1_raw"),
    "pseudobulk (raw)": (OUT / "mean_shared_ttt", "shared_ttt_T1_raw"),
    "both (raw)": (OUT / "own_mean_shared_ttt", "shared_ttt_T1_raw"),
}
COMPARISONS = [  # (A, B)
    ("shared_ttt, Colab rerun", "shared_ttt"),
    ("pseudobulk", "shared_ttt"),
    ("own tasks", "shared_ttt"),
    ("both", "shared_ttt"),
    ("pseudobulk", "shared_ttt, Colab rerun"),
    ("own tasks", "shared_ttt, Colab rerun"),
    ("both", "shared_ttt, Colab rerun"),
    ("both", "both, random pairs"),
    ("both, W = 300", "shared_ttt"),
    ("both, W = 300", "both"),
    ("both, W = 1000", "shared_ttt"),
    ("both, W = 1000", "both, W = 300"),
    ("both, W = 300, 8 draws", "both, W = 300"),
    ("both, W = 1000", "additive"),
    ("both, W = 3000", "both, W = 1000"),
    ("both, W = 10000", "both, W = 1000"),
    ("both, W = 10000", "both, W = 3000"),
    ("both, W = 3000", "shared_ttt"),
    ("both, W = 10000", "shared_ttt"),
    ("both, W = 3000", "additive"),
    ("both, W = 10000", "additive"),
    ("both, W = 10000, lr 1e-3", "both, W = 10000"),
    ("both, W = 10000, lr 1e-3", "shared_ttt"),
    ("both, W = 10000, lr 1e-3", "additive"),
    ("both", "shared"),
    ("shared_ttt", "shared"),
    ("both", "additive"),
    ("pseudobulk", "additive"),
    ("both (raw)", "both"),
    ("shared, both", "shared"),
    ("shared, both + TTT, both", "shared, both"),
    ("shared, both + TTT, both", "both"),
    ("shared, both + TTT, both", "additive"),
]


def scores(folder: Path, model: str):
    path = folder / "scores.csv"
    if not path.exists():
        return None
    s = pd.read_csv(path)
    s = s[(s["metric"] == METRIC) & (s["panel"] == PANEL) & (s["model"] == model)]
    return s.set_index("perturbation")["value"] if len(s) else None


def main() -> None:
    found = {label: scores(*where) for label, where in RUNS.items()}
    lines = ["# Exploratory round 2 on the validation doubles\n",
             f"Median {METRIC} on `{PANEL}` (lower is better), T = 1, diff-scored unless marked raw. "
             "PROTOCOL.md, \"Exploratory round 2\", fixes how these are read.\n",
             "| run | pairs | median |", "|---|---|---|"]
    for label, s in found.items():
        lines.append(f"| {label} | {'pending' if s is None else len(s)} | {'' if s is None else f'{s.median():.5f}'} |")
    lines += ["\n## Paired differences\n",
              "B minus A per pair, so positive means A is better; bootstrap 95% interval for the median "
              f"(10,000 resamples); ties are differences within {TIE:.0%} of B's value.\n",
              "| A vs B | pairs | median | 95% interval | A better / tie / B better |", "|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        if found[a] is None or found[b] is None:
            lines.append(f"| {a} vs {b} | pending | | | |")
            continue
        pairs = found[a].index.intersection(found[b].index)
        d = found[b][pairs] - found[a][pairs]
        rel = d / found[b][pairs]
        s = paired_summary(d, n_boot=10000, seed=0)
        better, worse = int((rel > TIE).sum()), int((rel < -TIE).sum())
        lines.append(f"| {a} vs {b} | {s['n']} | {s['median']:+.5f} | [{s['ci_low']:+.5f}, {s['ci_high']:+.5f}] | "
                     f"{better} / {len(pairs) - better - worse} / {worse} |")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
