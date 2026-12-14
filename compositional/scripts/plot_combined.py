"""Combined summary figure: five panels from three existing figures (CPU, ~1 min).

    cd stack-robustness            # repo root
    python compositional/scripts/plot_combined.py   # -> compositional/figures/composition_combined.{pdf,png}

A, B  = `report_overview` A, B (median wMSE per model, S-all and S-gene test)
C     = `report_icl_behavior` B (β_prompt: how much of the prompt gene's effect is used)
D     = `composition_poster` (S-all median wMSE, all pairs vs non-additive pairs)
E     = `composition_vs_additive` (per-pair model wMSE vs additive, three sub-panels)

Reuses the plotting code and numbers of plot_report.py, plot_poster.py and plot_extra.py. The S-gene
numbers (B, C) are read from results/compositional/report/*.csv, written by plot_report.py; run that
first if they are missing or stale.
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


report, poster, extra = _load("plot_report"), _load("plot_poster"), _load("plot_extra")
FAMILY, INK, MUTED, title = report.FAMILY, report.INK, report.MUTED, report.title


def panel_overview(ax_a, ax_b, per_seed):
    sall = report.official("s_all").groupby("model").value.median()
    report.dotplot(ax_a, report.SALL_MODELS, sall, None, sall["technical_duplicate"], sall["control_baseline"])
    title(ax_a, "A", "S-all: every pair, no training pairs (n = 131)")
    mean = per_seed.mean()
    report.dotplot(ax_b, report.SGENE_MODELS, mean, per_seed, mean["technical_duplicate"], mean["control_baseline"])
    title(ax_b, "B", "S-gene test: held-out genes (238 pairs, 5 seeds)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILY[f], label=lab, markersize=6) for f, lab in
               [("baseline", "baselines on measured effects"), ("readout", "STACK read-outs"),
                ("frozen", "frozen STACK (in-context)"), ("finetuned", "fine-tuned STACK")]]
    return handles


def panel_prompt_use(ax, beh):
    """report_icl_behavior panel B."""
    order = [("measured", "Measured double"), ("frozen", "Frozen STACK"), ("finetuned", "Fine-tuned STACK")]
    data = [beh.loc[beh.model == m, "beta_prompt"].dropna() for m, _ in order]
    parts = ax.boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True,
                       medianprops=dict(color="white", lw=2), whiskerprops=dict(color=MUTED),
                       capprops=dict(color=MUTED))
    for patch, (m, _) in zip(parts["boxes"], order):
        patch.set(facecolor=FAMILY[m], edgecolor=FAMILY[m])
    for i, d in enumerate(data, start=1):
        ax.text(d.median(), i + 0.3, f"median {d.median():.2f}".replace("-", "−"), fontsize=6.5,
                ha="center", va="bottom", color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks([1, 2, 3], [lab for _, lab in order])
    ax.set_ylim(0.5, 3.75)
    ax.axvline(0, color=MUTED, ls=":", lw=0.8)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel(r"$\beta_{\mathrm{prompt}}$ (0 = prompt ignored, 1 = fully added)")
    ax.tick_params(axis="y", length=0)
    n = beh[beh.model == "measured"].shape[0]
    title(ax, "C", "How much of the prompt is used")
    ax.text(0, -0.30, f"S-gene test pairs, both orders, 5 seeds ({n} pair-orders)", transform=ax.transAxes,
            fontsize=6, color=MUTED)


def panel_bars(ax):
    """composition_poster."""
    groups, results = poster.medians()
    x, width = np.arange(len(groups)), 0.19
    for i, (model, values) in enumerate(results.items()):
        bars = ax.bar(x + (i - 1.5) * width, values, width=width, color=poster.COLORS[model], label=model,
                      edgecolor="none")
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=6)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("median wMSE (lower is better)")
    ax.set_ylim(0, max(max(v) for v in results.values()) * 1.45)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1)
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=0.15)
    title(ax, "D", "S-all: all pairs vs non-additive pairs")


def panel_vs_additive(axes, w):
    """composition_vs_additive, three sub-panels."""
    models = ["weighted", "stack_frozen", "stack_both"]
    lo = w[["additive"] + models].min().min() * 0.7
    hi = w[["additive"] + models].max().max() * 1.4
    for ax, m in zip(axes, models):
        for g in extra.GROUPS:
            s = w[w.group == g]
            ax.scatter(s["additive"], s[m], s=9, alpha=0.85, color=extra.GROUP_COLORS[g], edgecolors="none",
                       label=extra.GROUP_LABELS[g])
        ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        wins = (w[m] < w["additive"]).mean()
        ax.set_title(f"{extra.LABELS[m]}\nbeats additive on {wins:.0%} of pairs", fontsize=7.5)
        ax.set_xlabel("additive wMSE per pair")
        ax.text(0.97, 0.04, "below line = better\nthan additive", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, color=MUTED)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("model wMSE per pair")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.1, borderaxespad=0.2)


def main() -> None:
    report.style()
    per_seed = pd.read_csv(report.NUMBERS / "sgene_test_per_seed_wmse.csv", index_col="seed")
    beh = pd.read_csv(report.NUMBERS / "sgene_test_behavior.csv")
    w = extra.load_wmse()

    fig = plt.figure(figsize=(7.6, 9.4), constrained_layout=True)
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[1.12, 0.95, 1.0], hspace=0.04)
    ax_a, ax_b = top.subplots(1, 2)
    handles = panel_overview(ax_a, ax_b, per_seed)
    top.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    ax_c, ax_d = mid.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.05]})
    panel_prompt_use(ax_c, beh)
    panel_bars(ax_d)
    axes_e = bot.subplots(1, 3)
    panel_vs_additive(axes_e, w)
    bot.suptitle("E  Each pair: model vs additive baseline (S-all, 131 pairs)", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    report.save(fig, "composition_combined")


if __name__ == "__main__":
    main()
