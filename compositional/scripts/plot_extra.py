"""Three extra S-all figures that explain the frozen-STACK results (CPU, ~1 min).

    cd stack-robustness            # repo root
    python compositional/scripts/plot_extra.py

Writes to compositional/figures/ (pdf + png each):
1. `composition_vs_additive`: one dot per pair, model wMSE vs additive wMSE (log scale). Below the
   diagonal = the model beats the additive baseline on that pair. Panels: weighted, frozen STACK
   (A→B), frozen STACK mean of both orders. Colour = additivity group.
2. `composition_halfsum`: a "half-sum" baseline, (A + B) / 2, next to the mean of STACK's two orders.
   If they score alike, STACK's two-order average is doing no more than halving the sum.
3. `composition_by_group`: wMSE per pair for additive pairs, weaker/stronger-than-sum pairs
   (buffering/synergy) and interaction pairs, separately.

All on the 2,000-HVG panel, graded against half of the cells (S-all, 131 pairs). The half-sum is not
in scores.csv: it is scored here with the same `EvalContext.score` as every other model, from the
same single effects as the additive baseline (checked: our additive reproduces scores.csv's).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results/compositional"
PROC = REPO / "data/processed/compositional"
OUT = REPO / "compositional/figures"
PANEL = "hvg2000"
GROUPS = ["additive", "buffering/synergy", "interaction"]
GROUP_LABELS = {"additive": "Additive pairs", "buffering/synergy": "Weaker/stronger than sum",
                "interaction": "Interaction"}
GROUP_COLORS = {"additive": "#BBBBBB", "buffering/synergy": "#D08C3F", "interaction": "#B03A48"}
LABELS = {"additive": "Additive (A + B)", "half_sum": "Half-sum ((A + B) / 2)", "weighted": "Weighted",
          "stack_frozen": "Frozen STACK A→B", "stack_both": "Frozen STACK, both orders",
          "technical_duplicate": "Duplicate"}
COLORS = {"additive": "#398477", "half_sum": "#C6A15B", "weighted": "#78ADA0", "stack_frozen": "#5975A4",
          "stack_both": "#8965A8"}


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 400})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf and .png")


def load_wmse() -> pd.DataFrame:
    """pairs x models wMSE (S-all, HVG, halves), plus the half-sum scored here."""
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.combine import to_profiles, weighted

    d = pd.read_csv(RESULTS / "s_all/scores.csv")
    d = d[(d.panel == PANEL) & (d.truth == "halves") & (d.metric == "wmse")]
    wide = d.pivot_table(index="perturbation", columns="model", values="value")

    ctx = EvalContext.load(PROC / "s_all_halves.npz")
    held, cols = list(ctx.truth.index), list(ctx.truth.columns)
    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        prof = pd.DataFrame(z["profiles"], index=z["conditions"].tolist(), columns=z["genes"].tolist())
    effects = prof.sub(prof.loc["control"], axis=1)
    singles = effects.loc[[c for c in effects.index if "+" not in c and c != "control"], cols]
    preds = {"additive_check": to_profiles(ctx.ctrl, weighted(singles, held, 1.0, 1.0)),
             "half_sum": to_profiles(ctx.ctrl, weighted(singles, held, 0.5, 0.5))}
    sc = ctx.score(preds)
    sc = sc[(sc.panel == PANEL) & (sc.metric == "wmse") & sc.model.isin(preds)]
    new = sc.pivot_table(index="perturbation", columns="model", values="value")
    gap = (new["additive_check"] - wide["additive"]).abs().max()
    print(f"check: our additive vs scores.csv additive, max |difference| in wMSE = {gap:.2e}")
    if gap > 1e-6:
        raise SystemExit("additive does not reproduce scores.csv; half-sum would not be comparable")
    wide["half_sum"] = new["half_sum"]
    groups = pd.read_csv(REPO / "splits/compositional/additivity_groups.csv", index_col="pair")["group"]
    wide["group"] = wide.index.map(groups)
    return wide


def fig_vs_additive(w: pd.DataFrame):
    models = ["weighted", "stack_frozen", "stack_both"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharex=True, sharey=True, constrained_layout=True)
    lo = w[["additive"] + models].min().min() * 0.7
    hi = w[["additive"] + models].max().max() * 1.4
    for ax, m in zip(axes, models):
        for g in GROUPS:
            s = w[w.group == g]
            ax.scatter(s["additive"], s[m], s=14, alpha=0.85, color=GROUP_COLORS[g], edgecolors="none",
                       label=GROUP_LABELS[g])
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        wins = (w[m] < w["additive"]).mean()
        ax.set_title(f"{LABELS[m]}\nbeats additive on {wins:.0%} of pairs", fontsize=9)
        ax.set_xlabel("Additive wMSE per pair")
        ax.text(0.97, 0.04, "below line = better\nthan additive", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, color="#444444")
    axes[0].set_ylabel("Model wMSE per pair")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Each pair: model vs additive baseline (S-all, 131 pairs)", fontsize=10, fontweight="bold")
    save(fig, "composition_vs_additive")


def fig_halfsum(w: pd.DataFrame):
    models = ["additive", "half_sum", "stack_both", "weighted"]
    sets = {"All pairs": w, "Non-additive pairs": w[w.group.isin(["buffering/synergy", "interaction"])]}
    long = pd.concat([s[models].melt(var_name="model", value_name="wmse").assign(subset=f"{k}\n(n = {len(s)})")
                      for k, s in sets.items()], ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    sns.boxplot(data=long, x="subset", y="wmse", hue="model", hue_order=models, palette=COLORS,
                showfliers=False, linewidth=0.8, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("wMSE per pair (lower is better)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [LABELS[x] for x in labels], frameon=False, fontsize=7, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.2))
    sns.despine(ax=ax)
    save(fig, "composition_halfsum")
    print("median wMSE:")
    print(pd.DataFrame({k: s[models].median() for k, s in sets.items()}).rename(index=LABELS).round(4).to_string())
    print(f"half-sum vs STACK both orders, per pair: STACK better on "
          f"{(w['stack_both'] < w['half_sum']).mean():.0%} of all pairs")


def fig_by_group(w: pd.DataFrame):
    models = ["additive", "half_sum", "weighted", "stack_frozen", "stack_both"]
    long = w[models + ["group"]].melt(id_vars="group", var_name="model", value_name="wmse")
    counts = w.group.value_counts()
    order = [f"{GROUP_LABELS[g]}\n(n = {counts.get(g, 0)})" for g in GROUPS]
    long["group"] = long["group"].map({g: o for g, o in zip(GROUPS, order)})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    sns.boxplot(data=long, x="group", y="wmse", hue="model", order=order, hue_order=models, palette=COLORS,
                showfliers=False, linewidth=0.8, ax=ax)
    sns.stripplot(data=long[long.group == order[2]], x="group", y="wmse", hue="model", order=order,
                  hue_order=models, dodge=True, palette=["black"] * len(models), size=2.5, legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("wMSE per pair (lower is better)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[: len(models)], [LABELS[x] for x in labels[: len(models)]], frameon=False, fontsize=7,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.text(0.01, 0.97, "interaction pairs: dots = each pair (only 10)", transform=ax.transAxes, ha="left",
            va="top", fontsize=7, color="#444444")
    sns.despine(ax=ax)
    save(fig, "composition_by_group")
    print("median wMSE by group:")
    print(w.groupby("group")[models].median().T.rename(index=LABELS).round(4).to_string())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="ticks", context="paper", font_scale=0.9,
                  rc={"pdf.fonttype": 42, "font.family": "sans-serif"})
    w = load_wmse()
    fig_vs_additive(w)
    fig_halfsum(w)
    fig_by_group(w)


if __name__ == "__main__":
    main()
