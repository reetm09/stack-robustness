"""Poster figure for the test-time training panel: median wMSE on the 26 test gene pairs, one row per
condition, each row adding one change to the row above, with the number of pairs where that change
lowered the error (strict wins). Reads only saved test scores. `--with-W10000` adds the third,
exploratory test read; run it only after `compare_round2_test_W10000.py` has read that run once.

    uv run python scripts/poster_ttt_figure.py [--with-W10000]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import BoxStyle, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "results/ttt/test_v2"
ROUND2 = ROOT / "results/ttt/test_v2_round2"
OUT = ROOT / "results/ttt/poster"
METRIC, PANEL = "wmse", "stack_genes"
BLUE, LIGHT_BLUE, GREY = "#257de0", "#84b9f3", "#8c8c8c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def scores(folder: Path, model: str) -> pd.Series:
    s = pd.read_csv(folder / "scores.csv")
    s = s[(s["metric"] == METRIC) & (s["panel"] == PANEL) & (s["model"] == model)]
    assert len(s) == 26, f"{model} in {folder}: {len(s)} pairs"
    return s.set_index("perturbation")["value"] * 1e3


def wins(new: pd.Series, old: pd.Series) -> int:
    return int((new < old.loc[new.index]).sum())


def bar(ax, y: float, value: float, height: float, color: str, radius_in: float) -> None:
    """A horizontal bar from 0 with a rounded data end and a square baseline end."""
    fig = ax.figure
    box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    x_per_in = (ax.get_xlim()[1] - ax.get_xlim()[0]) / box.width
    y_per_in = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
    r = radius_in * x_per_in
    # Start the bar r left of 0: the axes clip its left corners, so only the data end is rounded.
    ax.add_patch(FancyBboxPatch((-r, y - height / 2), value + r, height,
                                boxstyle=BoxStyle.Round(pad=0, rounding_size=r), mutation_aspect=y_per_in / x_per_in,
                                facecolor=color, edgecolor="none", zorder=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--with-W10000", action="store_true", help="add the third, exploratory test read")
    args = parser.parse_args()

    frozen = scores(TEST, "icl_T1_diff")
    shared = scores(TEST, "shared_T1_diff")
    ttt = scores(TEST, "shared_ttt_T1_diff")
    loss = scores(ROUND2 / "own_mean_shared_ttt", "shared_ttt_T1_diff")
    additive = scores(TEST, "additive")
    rows = [  # label, note, values, colour
        ("Frozen STACK", "pretrained, no fine-tuning", frozen, BLUE),
        ("Shared adapter", f"one adapter for all pairs\nbetter on {wins(shared, frozen)} of 26 pairs", shared, BLUE),
        ("+ per-pair TTT", f"tuned for each pair at test time\nbetter on {wins(ttt, shared)} of 26 pairs", ttt, BLUE),
        ("+ average-profile loss*", f"plus the pair's single-gene cells as tasks\nbetter on {wins(loss, ttt)} of 26 pairs",
         loss, LIGHT_BLUE),
    ]
    if args.with_W10000:
        heavy = scores(ROUND2 / "own_mean_shared_ttt_W10000", "shared_ttt_T1_diff")
        rows.append(("+ 100× the loss weight*", f"weight 10,000 instead of 100\nbetter on {wins(heavy, loss)} of 26 pairs",
                     heavy, LIGHT_BLUE))
    best = min(rows, key=lambda r: r[2].median())[2]
    rows.append(("Additive baseline", f"A's effect + B's effect\nbeats the best STACK row on {wins(additive, best)} of 26",
                 additive, GREY))

    plt.rcParams.update({"font.family": "Open Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(8.6, 0.98 * len(rows) + 1.3))
    fig.subplots_adjust(left=0.40, right=0.97, top=0.97, bottom=0.2 if len(rows) < 6 else 0.17)
    n = len(rows)
    ax.set_xlim(0, 19)
    ax.set_ylim(n - 0.4, -0.95)
    for x in (5, 10, 15):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    for i, (label, note, values, color) in enumerate(rows):
        median = values.median()
        bar(ax, i, median, 0.5, color, radius_in=0.05)
        ax.text(median + 0.3, i, f"{median:.1f}", va="center", ha="left", color=INK, fontsize=15)
        ax.text(-0.04, i - 0.12, label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK,
                fontsize=15, fontweight="semibold")
        ax.text(-0.04, i - 0.08, note, transform=ax.get_yaxis_transform(), ha="right", va="top", color=INK2,
                fontsize=11, linespacing=1.2)
    add = additive.median()
    ax.plot([add, add], [n - 1.25, -0.5], color="#4d4d4d", lw=1.5, zorder=3, solid_capstyle="butt")
    ax.text(add, -0.58, "additive baseline", ha="center", va="bottom", color=INK2, fontsize=11)
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10, 15])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, length=0, pad=6)
    ax.set_xlabel("Median wMSE × 1000 on 26 test gene pairs (lower is better)", color=INK2, fontsize=13,
                  labelpad=8)
    fig.text(0.012, 0.015, "Each row builds on the row above; \"better\" counts the pairs where it lowered the error."
             "\n*Exploratory: chosen after the first test run.", color=INK2, fontsize=11, linespacing=1.3)

    OUT.mkdir(parents=True, exist_ok=True)
    name = "ttt_poster_W10000" if args.with_W10000 else "ttt_poster"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    print("\n".join(f"{r[0].strip():28s} {r[2].median():6.2f}  {r[1]}" for r in rows))
    print(f"wrote {OUT}/{name}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
