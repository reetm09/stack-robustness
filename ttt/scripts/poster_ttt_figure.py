"""Poster figure for the test-time training panel: median wMSE on the 26 test gene pairs for each
condition, with 95% percentile-bootstrap intervals for the median (10,000 resamples of pairs, seed 0),
brackets giving the number of pairs where the right-hand condition has the lower wMSE (paired, strict),
and the technical duplicate as a dashed noise floor. Reads only saved test scores. `--with-W10000`
adds the third, exploratory test read; run it only after `compare_round2_test_W10000.py` has read
that run once.

    uv run python scripts/poster_ttt_figure.py [--with-W10000]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "results/ttt/test_v2"
ROUND2 = ROOT / "results/ttt/test_v2_round2"
OUT = ROOT / "results/ttt/poster"
METRIC, PANEL = "wmse", "stack_genes"
BLUES = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]  # ColorBrewer Blues: more adaptation, darker
GREY = "#969696"


def scores(folder: Path, model: str) -> pd.Series:
    s = pd.read_csv(folder / "scores.csv")
    s = s[(s["metric"] == METRIC) & (s["panel"] == PANEL) & (s["model"] == model)]
    assert len(s) == 26, f"{model} in {folder}: {len(s)} pairs"
    return s.set_index("perturbation")["value"].sort_index() * 1e3


def median_ci(values: pd.Series, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(values.to_numpy(), size=(n_boot, len(values))), axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--with-W10000", action="store_true", help="add the third, exploratory test read")
    args = parser.parse_args()

    conditions = [  # tick label, values, colour, exploratory
        ("Zero-shot\nSTACK", scores(TEST, "icl_T1_diff"), BLUES[0], False),
        ("STACK +\nLoRA", scores(TEST, "shared_T1_diff"), BLUES[1], False),
        ("+ per-pair\nTTT", scores(TEST, "shared_ttt_T1_diff"), BLUES[2], False),
        ("+ average-\nprofile loss*", scores(ROUND2 / "own_mean_shared_ttt", "shared_ttt_T1_diff"), BLUES[3], True),
    ]
    if args.with_W10000:
        conditions.append(("+ loss weight\n×100*", scores(ROUND2 / "own_mean_shared_ttt_W10000", "shared_ttt_T1_diff"),
                           BLUES[4], True))
    conditions.append(("Additive\nbaseline", scores(TEST, "additive"), GREY, False))
    duplicate = scores(TEST, "interpolated_duplicate")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8, "hatch.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(5.6 if len(conditions) < 6 else 6.4, 3.7))
    x = np.arange(len(conditions), dtype=float)
    x[-1] += 0.35  # set the baseline apart from the STACK conditions
    tops = []
    for xi, (label, values, color, exploratory) in zip(x, conditions):
        median = values.median()
        low, high = median_ci(values)
        ax.bar(xi, median, width=0.66, color=color, edgecolor="white" if exploratory else color,
               hatch="///" if exploratory else None, linewidth=0, zorder=2)
        ax.errorbar(xi, median, yerr=[[median - low], [high - median]], fmt="none", ecolor="#252525",
                    elinewidth=1, capsize=3, capthick=1, zorder=3)
        ax.text(xi, 1.6, f"{median:.1f}", ha="center", va="center", fontsize=9,
                color="white" if color in BLUES[2:] else "#252525", zorder=4,
                bbox=dict(boxstyle="square,pad=0.15", fc=color, ec="none") if exploratory else None)
        tops.append(high)

    # Paired brackets: pairs (of 26) where the right-hand condition has the lower wMSE. Brackets that
    # share a bar are staggered so that they never meet.
    def bracket(i: int, j: int, level: float) -> None:
        a, b = conditions[i][1], conditions[j][1]
        lower = int((b < a.loc[b.index]).sum())
        left, right = x[i] + 0.05, x[j] - 0.05
        ax.plot([left, left, right, right], [level - 0.8, level, level, level - 0.8], color="#252525", lw=0.8,
                zorder=3)
        ax.text((left + right) / 2, level + 0.3, f"{lower}/26", ha="center", va="bottom", fontsize=8.5)

    best = min(range(len(conditions) - 1), key=lambda k: conditions[k][1].median())
    spans = [(i, i + 1) for i in range(len(conditions) - 2)] + [(best, len(conditions) - 1)]
    levels = []
    for i, j in spans:
        level = max(tops[i:j + 1]) + 1.5
        if levels and abs(level - levels[-1]) < 2.6:
            level = levels[-1] + 2.6
        levels.append(level)
        bracket(i, j, level)

    ax.axhline(duplicate.median(), color="#252525", lw=1, ls=(0, (4, 3)), zorder=1,
               label="Technical duplicate (noise floor)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=2.6, borderaxespad=0.2)
    ax.set_xticks(x, [c[0] for c in conditions], fontsize=9)
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.set_ylim(0, max(levels) + 6)
    ax.set_ylabel(r"Median wMSE, $\times10^{-3}$ (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=5)
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    name = "ttt_poster_W10000" if args.with_W10000 else "ttt_poster"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400)
    for (label, values, _, _), top in zip(conditions, tops):
        print(f"{label.replace(chr(10), ' '):26s} median {values.median():5.2f}  CI to {top:5.2f}")
    print(f"technical duplicate median {duplicate.median():.2f}")
    print(f"wrote {OUT}/{name}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
