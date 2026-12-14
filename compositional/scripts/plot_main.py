"""Main results figure (4 panels) from the scored results (CPU, ~1 min).

    cd stack-robustness            # repo root
    python compositional/scripts/plot_main.py     # -> compositional/figures/composition_main.{pdf,png}

Panels (all on the 2,000-HVG panel, graded against half of the cells):
- A. S-all, frozen composition: per-pair wMSE; dashed line = technical-duplicate median.
- B. S-all, how much of each gene's effect is kept: β_prompt vs β_query per pair-order (top-200 DE genes),
     measured truth vs frozen STACK (A→B, both orders) and the mean of both orders. Truth comes
     from `behavior.csv`; STACK's betas are fitted here the same way (`behavior.behavior_table`,
     same genes) from `stack/s_all/frozen.npz`, since behavior.csv holds no STACK rows.
- C. S-all, non-additive pairs (buffering/synergy + interaction): per-pair wMSE.
- D. S-gene test by category: mean over seeds of each seed's median wMSE, only seeds where every
     model ran (fine-tuned STACK: seeds 0, 1, 4) and only pairs every model scored; dots = seeds.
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
SPLITS = REPO / "splits/compositional"
PROC = REPO / "data/processed/compositional"
OUT = REPO / "compositional/figures"
PANEL = "hvg2000"
CATS = ["seen 2/2", "unseen 1/2", "unseen 2/2"]

LABELS = {
    "additive": "Additive", "weighted": "Weighted", "prompt_only": "Prompt only", "query_only": "Query only",
    "stack_frozen": "Frozen A→B", "stack_frozen_ba": "Frozen B→A", "stack_both": "Frozen, both orders",
    "ridge": "Ridge", "stack_embed_ridge": "Embedding ridge", "stack_finetuned": "Fine-tuned A→B",
    "stack_finetuned_both": "Fine-tuned, both orders", "technical_duplicate": "Duplicate",
}
COLORS = {
    "additive": "#398477", "weighted": "#78ADA0", "prompt_only": "#AAAAAA", "query_only": "#CCCCCC",
    "stack_frozen": "#5975A4", "stack_frozen_ba": "#91A8CC", "stack_both": "#8965A8", "ridge": "#C6A15B",
    "stack_embed_ridge": "#CC8963", "stack_finetuned": "#B65C48", "stack_finetuned_both": "#914333",
    "technical_duplicate": "#555555",
}


def load_scores(split: str) -> pd.DataFrame:
    """Wide scores: one row per (model, pair), one column per metric; HVG panel, halves truth."""
    df = pd.read_csv(RESULTS / split / "scores.csv")
    df = df[(df["panel"] == PANEL) & (df["truth"] == "halves")]
    return (df.pivot_table(index=["model", "perturbation"], columns="metric", values="value", aggfunc="first")
            .reset_index().rename(columns={"perturbation": "pair"}))


def panel_title(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", fontsize=9)


def boxplot(ax, df, models, metric):
    models = [m for m in models if m in set(df["model"])]
    d = df[df["model"].isin(models)].dropna(subset=[metric])
    sns.boxplot(data=d, x=metric, y="model", order=models, hue="model", hue_order=models, palette=COLORS,
                legend=False, showfliers=False, linewidth=0.8, ax=ax)
    ax.set_yticks(range(len(models)), [LABELS[m] for m in models])
    ax.set_ylabel("")


def stack_behavior() -> pd.DataFrame:
    """β_prompt/β_query for frozen STACK (diff, both orders) and its two-order mean, as in behavior.csv."""
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.behavior import behavior_table, both_orders, top_de_genes
    from stack_compositional.combine import flip
    from stack_compositional.stack_run import load_run

    ctx = EvalContext.load(PROC / "s_all_halves.npz")
    held = list(ctx.truth.index)
    genes = top_de_genes(ctx, PANEL, 200)
    truth = ctx.truth.sub(ctx.ctrl, axis=1)
    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        prof = pd.DataFrame(z["profiles"], index=z["conditions"].tolist(), columns=z["genes"].tolist())
    effects = prof.sub(prof.loc["control"], axis=1)
    singles = effects.loc[[c for c in effects.index if "+" not in c and c != "control"]]
    cols = list(ctx.truth.columns)
    orders = both_orders(held)
    diff = load_run(RESULTS / "stack/s_all/frozen.npz")["pairs"]["diff"].loc[orders, cols]
    frozen = diff.sub(ctx.ctrl.reindex(cols), axis=1)  # effect = profile - control
    both = (frozen + frozen.rename(index=flip).loc[orders]) / 2
    out = [behavior_table(pred, singles, genes, truth=truth).assign(model=name)
           for name, pred in {"stack_frozen": frozen, "stack_both": both}.items()]
    return pd.concat(out, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="ticks", context="paper", font_scale=0.9,
                  rc={"pdf.fonttype": 42, "font.family": "sans-serif",
                      "axes.spines.top": False, "axes.spines.right": False})
    groups = pd.read_csv(SPLITS / "additivity_groups.csv", index_col="pair")["group"]
    sall = load_scores("s_all")
    sall["group"] = sall["pair"].map(groups)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)

    # A. Frozen composition (S-all)
    ax = axes[0, 0]
    boxplot(ax, sall, ["additive", "weighted", "prompt_only", "query_only", "stack_frozen", "stack_frozen_ba",
                       "stack_both"], "wmse")
    dup = sall.loc[sall["model"] == "technical_duplicate", "wmse"].median()
    ax.axvline(dup, color="black", ls="--", lw=1, label="Split-half duplicate")
    ax.set_xlabel("wMSE per pair (lower is better)")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    panel_title(ax, "A", "Frozen composition (S-all)")

    # B. Constituent effect recovery (S-all)
    ax = axes[0, 1]
    beh = pd.concat([pd.read_csv(RESULTS / "s_all/behavior.csv").query("model == 'truth'"), stack_behavior()],
                    ignore_index=True)
    for model, label, color in [("truth", "Measured", "#398477"), ("stack_frozen", "Frozen STACK", "#5975A4"),
                                ("stack_both", "Frozen, both orders", "#8965A8")]:
        d = beh[beh["model"] == model]
        ax.scatter(d["beta_prompt"], d["beta_query"], s=10, alpha=0.3, color=color, label=label,
                   edgecolors="none")
        ax.scatter(d["beta_prompt"].median(), d["beta_query"].median(), s=65, marker="X", color=color,
                   edgecolor="black", linewidth=0.5)
    ax.axhline(1, color="grey", ls="--", lw=0.7)
    ax.axvline(1, color="grey", ls="--", lw=0.7)
    ax.scatter([0, 1, 1], [1, 0, 1], marker="+", color="black", s=40, zorder=5)
    lo, hi = np.nanpercentile(beh[["beta_prompt", "beta_query"]].to_numpy(), [1, 99])
    ax.set_xlim(min(lo, -0.2), max(hi, 1.6))
    ax.set_ylim(min(lo, -0.2), max(hi, 1.6))
    ax.set_xlabel(r"$\beta_{\mathrm{prompt}}$")
    ax.set_ylabel(r"$\beta_{\mathrm{query}}$")
    leg = ax.legend(frameon=False, fontsize=6, loc="upper right", markerscale=1.8)
    for h in leg.legend_handles:
        h.set_alpha(1)
    panel_title(ax, "B", "How much of each gene's effect is kept (S-all)")

    # C. Non-additive pairs (S-all), wMSE
    ax = axes[1, 0]
    nonadd = sall[sall["group"].isin(["buffering/synergy", "interaction"])]
    boxplot(ax, nonadd, ["additive", "weighted", "prompt_only", "query_only", "stack_frozen", "stack_frozen_ba",
                         "stack_both"], "wmse")
    dup = nonadd.loc[nonadd["model"] == "technical_duplicate", "wmse"].median()
    ax.axvline(dup, color="black", ls="--", lw=1)
    ax.set_xlabel("wMSE per pair (lower is better)")
    panel_title(ax, "C", f"Non-additive pairs (S-all, n={nonadd['pair'].nunique()})")

    # D. Held-out genes (S-gene test)
    ax = axes[1, 1]
    models = ["additive", "weighted", "ridge", "stack_embed_ridge", "stack_finetuned", "stack_finetuned_both"]
    frames = []
    for k in range(5):
        d = load_scores(f"s_gene_seed{k}").assign(seed=k)
        cond = pd.read_csv(SPLITS / f"s_gene_seed{k}_conditions.csv", index_col="condition")["category"]
        frames.append(d.assign(category=d["pair"].map(cond)))
    sgene = pd.concat(frames, ignore_index=True)
    sgene = sgene[sgene["model"].isin(models)].dropna(subset=["wmse"])
    models = [m for m in models if m in set(sgene["model"])]
    seeds = sorted(set.intersection(*[set(sgene.loc[sgene["model"] == m, "seed"]) for m in models]))
    d = sgene[sgene["seed"].isin(seeds)]
    n_models = d.groupby(["seed", "pair"])["model"].nunique()
    complete = n_models[n_models == len(models)].reset_index()[["seed", "pair"]]
    d = d.merge(complete, on=["seed", "pair"])
    per_seed = d.groupby(["seed", "category", "model"])["wmse"].median().reset_index()
    sns.barplot(data=per_seed, x="category", y="wmse", hue="model", order=CATS, hue_order=models, palette=COLORS,
                errorbar=None, ax=ax)
    sns.stripplot(data=per_seed, x="category", y="wmse", hue="model", order=CATS, hue_order=models, dodge=True,
                  palette=["black"] * len(models), size=2, jitter=False, legend=False, ax=ax)
    n_pairs = d.drop_duplicates(["seed", "pair"]).groupby("category").size()
    ax.set_xticks(range(len(CATS)), [f"{lab}\n(n={n_pairs.get(c, 0)})" for c, lab in
                                     zip(CATS, ["Both seen", "One unseen", "Both unseen"])], fontsize=7)
    ax.set_xlabel("Genes seen in training pairs")
    ax.set_ylabel("wMSE (mean of per-seed medians)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[: len(models)], [LABELS.get(x, x) for x in labels[: len(models)]], frameon=False,
              fontsize=6, ncol=2, loc="upper left")
    ax.set_ylim(0, per_seed["wmse"].max() * 1.35)
    panel_title(ax, "D", f"Held-out genes (S-gene test, seeds {', '.join(map(str, seeds))})")

    for ext, kw in (("pdf", {}), ("png", {"dpi": 400})):
        fig.savefig(OUT / f"composition_main.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"panel D seeds {seeds}; pairs per category {n_pairs.to_dict()}")
    print(f"wrote {OUT / 'composition_main.pdf'} and .png")


if __name__ == "__main__":
    main()
