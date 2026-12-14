"""Poster bar chart: S-all median wMSE, all pairs vs non-additive pairs (CPU, seconds).

    cd stack-robustness            # repo root
    python compositional/scripts/plot_poster.py   # -> compositional/figures/composition_poster.{pdf,png}

Values are computed from `results/compositional/s_all/scores.csv` (2,000-HVG panel, graded against
half of the cells), not typed in, so the chart follows the results. "Symmetric STACK" = frozen STACK,
mean of both prompt orders (`stack_both`). Non-additive = buffering/synergy + interaction
(`splits/compositional/additivity_groups.csv`).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "compositional/figures"
MODELS = {"additive": "Additive", "weighted": "Weighted", "stack_frozen": "Frozen STACK",
          "stack_both": "Symmetric STACK"}
COLORS = {"Additive": "#398477", "Weighted": "#94BEB1", "Frozen STACK": "#5975A4", "Symmetric STACK": "#8965A8"}


def medians() -> tuple[list, dict]:
    groups = pd.read_csv(REPO / "splits/compositional/additivity_groups.csv", index_col="pair")["group"]
    d = pd.read_csv(REPO / "results/compositional/s_all/scores.csv")
    d = d[(d.panel == "hvg2000") & (d.truth == "halves") & (d.metric == "wmse") & d.model.isin(MODELS)]
    nonadd = d[d.perturbation.map(groups).isin(["buffering/synergy", "interaction"])]
    labels = [f"All combinations\n(n = {d.perturbation.nunique()})",
              f"Non-additive\n(n = {nonadd.perturbation.nunique()})"]
    a, n = d.groupby("model").value.median(), nonadd.groupby("model").value.median()
    return labels, {MODELS[m]: [a[m], n[m]] for m in MODELS}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups, results = medians()
    for model, (a, n) in results.items():
        print(f"{model:16s} all {a:.4f}  non-additive {n:.4f}")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x, width = np.arange(len(groups)), 0.19
    for i, (model, values) in enumerate(results.items()):
        bars = ax.bar(x + (i - 1.5) * width, values, width=width, color=COLORS[model], label=model,
                      edgecolor="none")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax.set_xticks(x, groups)
    ax.set_ylabel("Median weighted MSE (lower is better)")
    ax.set_ylim(0, max(max(v) for v in results.values()) * 1.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=11)
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(OUT / "composition_poster.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(OUT / "composition_poster.png", dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"wrote {OUT / 'composition_poster.pdf'} and .png")


if __name__ == "__main__":
    main()
