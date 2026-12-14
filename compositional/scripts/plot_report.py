"""Figures and derived numbers for the results report, REPORT.md (CPU, ~3 min).

    cd stack-robustness            # repo root
    python compositional/scripts/plot_report.py

Writes figures to compositional/figures/report_*.{pdf,png} and the numbers behind them to
results/compositional/report/*.csv (REPORT.md quotes those files, not hand-typed values).

1. `report_overview`: median wMSE per model, S-all (131 pairs) and S-gene test (5 seeds; one dot per
   seed, bar = mean of seeds). Log scale; dashed = technical duplicate (noise ceiling), dotted =
   control (no change).
2. `report_icl_behavior`: how much of each gene's measured effect a prediction carries
   (β_prompt, β_query; least squares on each pair's top-200 DE genes, `behavior.behavior_table`).
   S-gene test pairs, both orders, all 5 seeds: measured double vs frozen STACK vs fine-tuned STACK.
3. `report_finetuning`: A. validation wMSE vs training step (`selection/per_seed.csv`, "diff");
   B. test wMSE per seed, frozen → fine-tuned on the same pairs.
4. `report_stack_singles`: STACK's predicted single-gene effects (frozen S-all run, diff − query)
   vs the measured ones: size per gene and Pearson r per gene (HVG panel).

Frozen STACK on the S-gene test pairs: frozen STACK is not trained, and the S-all run predicted
every pair in both orders, so its saved predictions are scored here against each S-gene seed's
test context with the same `EvalContext.score` and `score_stack.stack_models` as the tables (check:
the same code reproduces the S-all table, 0.0610). These rows are not in scores.csv.
"""

import importlib.util
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results/compositional"
PROC = REPO / "data/processed/compositional"
OUT = REPO / "compositional/figures"
NUMBERS = RESULTS / "report"
PANEL = "hvg2000"
SEEDS = range(5)
FT_RUN = RESULTS / "stack/finetune/final/s_gene_seed{k}_all_cross_cell_stop2000/finetuned.npz"
FROZEN_RUN = RESULTS / "stack/s_all/frozen.npz"

# Colour = model family (checked: OKLab ΔE ≥ 10.9 under deutan/protan simulation, ≥ 15 normal vision).
FAMILY = {"baseline": "#4E9E86", "frozen": "#1F4E9A", "finetuned": "#C2502F", "readout": "#E3B23C",
          "measured": "#3D3D3D"}
INK, MUTED = "#222222", "#777777"

SALL_MODELS = [  # (model, label, family)
    ("additive", "Additive (A + B)", "baseline"),
    ("weighted", "Weighted (shrunk sum)", "baseline"),
    ("query_only", "Query only (B)", "baseline"),
    ("stack_frozen", "Frozen STACK, A→B", "frozen"),
    ("stack_both", "Frozen STACK, mean of orders", "frozen"),
    ("weighted_stack", "Weighted, STACK's singles", "readout"),
]
SGENE_MODELS = [
    ("additive", "Additive (A + B)", "baseline"),
    ("weighted", "Weighted (shrunk sum)", "baseline"),
    ("ridge", "Ridge on single effects", "baseline"),
    ("stack_embed_ridge", "STACK embedding + ridge", "readout"),
    ("frozen", "Frozen STACK, A→B", "frozen"),
    ("frozen_both", "Frozen STACK, mean of orders", "frozen"),
    ("stack_finetuned", "Fine-tuned STACK, A→B", "finetuned"),
    ("stack_finetuned_both", "Fine-tuned STACK, mean of orders", "finetuned"),
]


def _score_stack():
    spec = importlib.util.spec_from_file_location("score_stack", Path(__file__).parent / "score_stack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
        "axes.grid": False, "lines.linewidth": 2,
    })


def title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", fontweight="bold")


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


def official(split: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / split / "scores.csv")
    return d[(d.panel == PANEL) & (d.truth == "halves") & (d.metric == "wmse")]


# --- derived numbers ---------------------------------------------------------------------------------

def frozen_on_sgene_and_behavior() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-seed median wMSE incl. frozen STACK on the test pairs, β table for the test pairs)."""
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.behavior import behavior_table, both_orders, top_de_genes
    from stack_compositional.stack_run import load_run

    stack_models = _score_stack().stack_models
    frozen = load_run(FROZEN_RUN)["pairs"]
    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        prof = pd.DataFrame(z["profiles"], index=z["conditions"].tolist(), columns=z["genes"].tolist())
    effects = prof.sub(prof.loc["control"], axis=1)
    singles = effects.loc[[c for c in effects.index if "+" not in c and c != "control"]]

    # sanity check: this code reproduces the S-all table for frozen STACK
    ctx = EvalContext.load(PROC / "s_all_halves.npz")
    sc = ctx.score({"f": stack_models(frozen, list(ctx.truth.index), list(ctx.truth.columns))["stack_frozen"]})
    check = sc[(sc.panel == PANEL) & (sc.metric == "wmse") & (sc.model == "f")].value.median()
    table = official("s_all").query("model == 'stack_frozen'").value.median()
    assert abs(check - table) < 1e-9, (check, table)

    rows, beh = [], []
    for k in SEEDS:
        ctx = EvalContext.load(PROC / f"s_gene_seed{k}_halves.npz")
        held, cols = list(ctx.truth.index), list(ctx.truth.columns)
        fz = stack_models(frozen, held, cols)
        sc = ctx.score({"frozen": fz["stack_frozen"], "frozen_both": fz["stack_both"]})
        sc = sc[(sc.panel == PANEL) & (sc.metric == "wmse") & sc.model.isin(["frozen", "frozen_both"])]
        off = official(f"s_gene_seed{k}")
        med = pd.concat([sc, off]).groupby("model").value.median()
        rows.append(med.rename(k))
        # β per pair-order, measured vs frozen vs fine-tuned, on the same genes
        genes = top_de_genes(ctx, PANEL, 200)
        orders = both_orders(held)
        truth = ctx.truth.sub(ctx.ctrl, axis=1)
        ft = load_run(Path(str(FT_RUN).format(k=k)))["pairs"]["diff"]
        for name, src in (("frozen", frozen["diff"]), ("finetuned", ft)):
            pred = src.loc[orders, cols].sub(ctx.ctrl.reindex(cols), axis=1)
            beh.append(behavior_table(pred, singles, genes, truth=truth).assign(model=name, seed=k))
        meas = pd.concat([truth.loc[held], truth.loc[held].rename(index=lambda p: "+".join(p.split("+")[::-1]))])
        beh.append(behavior_table(meas.loc[orders], singles, genes).assign(model="measured", seed=k))
    per_seed = pd.DataFrame(rows).rename_axis("seed")
    return per_seed, pd.concat(beh, ignore_index=True)


def stack_singles_table() -> pd.DataFrame:
    """Per single gene: size of STACK's predicted effect and of the measured one, and their Pearson r."""
    from stack_robustness.evaluation import EvalContext
    from stack_compositional.cpu_baselines import stack_single_effects
    from stack_compositional.stack_run import load_run

    ctx = EvalContext.load(PROC / "s_all_halves.npz")
    hvg = list(ctx.panels[PANEL])
    with np.load(PROC / "profiles_all.npz", allow_pickle=False) as z:
        prof = pd.DataFrame(z["profiles"], index=z["conditions"].tolist(), columns=z["genes"].tolist())
    effects = prof.sub(prof.loc["control"], axis=1)
    pred = stack_single_effects(load_run(FROZEN_RUN)["singles"])
    genes = [g for g in pred.index if g in effects.index]
    s, m = pred.loc[genes, hvg], effects.loc[genes, hvg]
    return pd.DataFrame({
        "stack_norm": np.linalg.norm(s, axis=1), "measured_norm": np.linalg.norm(m, axis=1),
        "pearson": [np.corrcoef(s.loc[g], m.loc[g])[0, 1] for g in genes],
    }, index=pd.Index(genes, name="gene"))


# --- figures -----------------------------------------------------------------------------------------

def dotplot(ax, models, values: dict, per_seed: pd.DataFrame | None, ceiling, floor):
    """Horizontal dot/bar plot on a log axis; model identity = row label, colour = family."""
    y = np.arange(len(models))[::-1]
    for yi, (m, label, fam) in zip(y, models):
        v = values[m]
        ax.hlines(yi, 1e-3, v, color=FAMILY[fam], lw=2, alpha=0.35)
        ax.scatter([v], [yi], s=46, color=FAMILY[fam], zorder=3, edgecolor="white", linewidth=1.5)
        if per_seed is not None:
            ax.scatter(per_seed[m], np.full(len(per_seed), yi), s=10, color=FAMILY[fam], alpha=0.55,
                       zorder=2, edgecolor="none")
        right = max(v, per_seed[m].max()) if per_seed is not None else v
        ax.text(right * 1.18, yi, f"{v:.4f}", fontsize=6.5, color=INK, va="center")
    ax.set_yticks(y, [label for _, label, _ in models])
    ax.axvline(ceiling, color=INK, ls="--", lw=1)
    ax.axvline(floor, color=INK, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(2e-3, 0.6)
    ax.set_ylim(-1.2, len(models) - 0.4)
    ax.text(ceiling * 1.08, -0.9, "noise ceiling", fontsize=6.5, color=INK)
    ax.text(floor * 0.93, -0.9, "no change", fontsize=6.5, color=INK, ha="right")
    ax.set_xlabel("median wMSE (log scale, lower is better)")
    ax.tick_params(axis="y", length=0)


def fig_overview(per_seed: pd.DataFrame):
    sall = official("s_all").groupby("model").value.median()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    dotplot(axes[0], SALL_MODELS, sall, None, sall["technical_duplicate"], sall["control_baseline"])
    title(axes[0], "A", "S-all: every pair, no training pairs (n = 131)")
    mean = per_seed.mean()
    dotplot(axes[1], SGENE_MODELS, mean, per_seed, mean["technical_duplicate"], mean["control_baseline"])
    title(axes[1], "B", "S-gene test: held-out genes (238 pairs, 5 seeds)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILY[f], label=lab, markersize=6) for f, lab in
               [("baseline", "baselines on measured effects"), ("readout", "STACK read-outs"),
                ("frozen", "frozen STACK (in-context)"), ("finetuned", "fine-tuned STACK")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.09))
    save(fig, "report_overview")


def fig_behavior(beh: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    order = [("measured", "Measured double"), ("frozen", "Frozen STACK"), ("finetuned", "Fine-tuned STACK")]
    for m, label in order:
        d = beh[beh.model == m]
        ax.scatter(d.beta_prompt, d.beta_query, s=7, alpha=0.25, color=FAMILY[m], edgecolor="none")
        ax.scatter(d.beta_prompt.median(), d.beta_query.median(), s=80, marker="X", color=FAMILY[m],
                   edgecolor="white", linewidth=1.2, zorder=4, label=f"{label} (median)")
    ax.axhline(1, color=MUTED, ls="--", lw=0.8)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.axvline(0, color=MUTED, ls=":", lw=0.8)
    ax.annotate("A + B", (1, 1), xytext=(1.12, 1.25), fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.annotate("query only", (0, 1), xytext=(0.08, 1.38), fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlim(-0.6, 1.8)
    ax.set_ylim(-0.1, 1.7)
    ax.set_xlabel(r"$\beta_{\mathrm{prompt}}$: share of the prompt gene's effect")
    ax.set_ylabel(r"$\beta_{\mathrm{query}}$: share of the query gene's effect")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.5,
              handletextpad=0.2, columnspacing=0.8)
    title(ax, "A", "What the prediction is made of")

    ax = axes[1]
    data = [beh.loc[beh.model == m, "beta_prompt"].dropna() for m, _ in order]
    parts = ax.boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True,
                       medianprops=dict(color="white", lw=2), whiskerprops=dict(color=MUTED),
                       capprops=dict(color=MUTED))
    for patch, (m, _) in zip(parts["boxes"], order):
        patch.set(facecolor=FAMILY[m], edgecolor=FAMILY[m])
    for i, (d, (m, _)) in enumerate(zip(data, order), start=1):
        ax.text(d.median(), i + 0.3, f"median {d.median():.2f}".replace("-", "\u2212"), fontsize=6.5,
                ha="center", va="bottom", color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks([1, 2, 3], [lab for _, lab in order])
    ax.axvline(0, color=MUTED, ls=":", lw=0.8)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel(r"$\beta_{\mathrm{prompt}}$ (0 = prompt ignored, 1 = fully added)")
    ax.tick_params(axis="y", length=0)
    title(ax, "B", "How much of the prompt is used")
    n = beh[beh.model == "measured"].shape[0]
    fig.text(0.01, -0.10, f"S-gene test pairs, both orders, 5 seeds ({n} pair-orders); top-200 DE genes per pair.",
             fontsize=6.5, color=MUTED)
    save(fig, "report_icl_behavior")


def fig_finetuning(per_seed: pd.DataFrame):
    val = pd.read_csv(RESULTS / "stack/finetune/selection/per_seed.csv").query("output == 'diff'")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    ax = axes[0]
    for scope, ls, label in (("all_cross_cell", "-", "LoRA on all cross-cell layers (chosen)"),
                             ("final_block", "--", "LoRA on final block only")):
        d = val[val.scope == scope]
        for k, s in d.groupby("seed"):
            ax.plot(s.step, s.wmse, color=FAMILY["finetuned"], lw=0.8, alpha=0.25, ls=ls)
        m = d.groupby("step").wmse.mean()
        ax.plot(m.index, m.values, color=FAMILY["finetuned"], ls=ls, marker="o", markersize=4, label=label)
    add = val.groupby("seed").wmse_additive.first().mean()
    q = val.groupby("seed").wmse_query.first().mean()
    ax.axhline(add, color=FAMILY["baseline"], lw=1.5)
    ax.text(2000, add * 1.06, f"additive {add:.4f}", ha="right", fontsize=6.5, color=INK)
    ax.axhline(q, color=MUTED, lw=1, ls=":")
    ax.text(2000, q * 1.03, f"query only {q:.4f}", ha="right", fontsize=6.5, color=INK)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xlabel("fine-tuning step (0 = frozen STACK)")
    ax.set_ylabel("validation wMSE (mean of orders)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    title(ax, "A", "Validation: wMSE falls but levels off")

    ax = axes[1]
    pairs = [("frozen", "stack_finetuned", "A→B"), ("frozen_both", "stack_finetuned_both", "mean of orders")]
    for j, (a, b, lab) in enumerate(pairs):
        x = np.array([0, 1]) + 2.4 * j
        for k in per_seed.index:
            ax.plot(x, [per_seed.loc[k, a], per_seed.loc[k, b]], color=MUTED, lw=0.8, alpha=0.6)
        ax.scatter(np.full(5, x[0]), per_seed[a], color=FAMILY["frozen"], s=18, zorder=3)
        ax.scatter(np.full(5, x[1]), per_seed[b], color=FAMILY["finetuned"], s=18, zorder=3)
        ma, mb = per_seed[a].mean(), per_seed[b].mean()
        ax.plot(x, [ma, mb], color=INK, lw=2, zorder=4)
        ax.text(x.mean(), max(per_seed[a].max(), per_seed[b].max()) * 1.08,
                f"{lab}\n{ma:.4f} → {mb:.4f} ({100 * (mb / ma - 1):+.0f}%)".replace("-", "\u2212"), ha="center", fontsize=6.5)
    add = per_seed["additive"]
    ax.axhspan(add.min(), add.max(), color=FAMILY["baseline"], alpha=0.18, lw=0)
    ax.text(1.7, add.max() + 0.001, "additive (range over seeds)", fontsize=6.5, va="bottom", ha="center", color=INK)
    ax.set_xticks([0, 1, 2.4, 3.4], ["frozen", "fine-tuned", "frozen", "fine-tuned"])
    ax.set_xlim(-0.8, 4.2)
    ax.set_ylim(0, per_seed[["frozen", "stack_finetuned"]].to_numpy().max() * 1.35)
    ax.set_ylabel("test wMSE (median per seed)")
    title(ax, "B", "Test, same pairs: −30%, still 2.5× additive")
    save(fig, "report_finetuning")


def fig_singles(single: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    ax = axes[0]
    ax.scatter(single.measured_norm, single.stack_norm, s=14, color=FAMILY["frozen"], alpha=0.7, edgecolor="none")
    lim = np.array([single.min(numeric_only=True)[["stack_norm", "measured_norm"]].min() * 0.8,
                    single.max(numeric_only=True)[["stack_norm", "measured_norm"]].max() * 1.2])
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.text(lim[1] * 0.75, lim[1] * 0.75 * 1.15, "same size", fontsize=6.5, color=INK, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("measured single-gene effect size (L2, 2,000 HVG)")
    ax.set_ylabel("STACK's predicted effect size")
    ratio = np.median(single.stack_norm / single.measured_norm)
    title(ax, "A", f"Too small: median ratio {ratio:.2f}")
    ax = axes[1]
    ax.hist(single.pearson, bins=np.linspace(-1, 1, 41), color=FAMILY["frozen"], edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=INK, lw=1)
    med = single.pearson.median()
    ax.axvline(med, color=FAMILY["finetuned"], lw=1.5, ls="--")
    ax.text(med - 0.04, ax.get_ylim()[1] * 0.92, f"median r = {med:.2f}".replace("-", "\u2212"), ha="right", fontsize=6.5)
    ax.set_xlabel("Pearson r, STACK's vs measured effect (per gene)")
    ax.set_ylabel("single genes")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    title(ax, "B", f"Not the measured pattern: r < 0 for {100 * (single.pearson < 0).mean():.0f}% of {len(single)} genes")
    save(fig, "report_stack_singles")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    NUMBERS.mkdir(parents=True, exist_ok=True)
    style()
    per_seed, beh = frozen_on_sgene_and_behavior()
    single = stack_singles_table()
    per_seed.to_csv(NUMBERS / "sgene_test_per_seed_wmse.csv")
    beh.to_csv(NUMBERS / "sgene_test_behavior.csv", index=False)
    single.to_csv(NUMBERS / "stack_singles_vs_measured.csv")
    summary = beh.groupby("model")[["beta_prompt", "beta_query", "r2"]].median()
    summary.to_csv(NUMBERS / "sgene_test_behavior_medians.csv")
    print(per_seed[[m for m, _, _ in SGENE_MODELS] + ["technical_duplicate", "control_baseline"]].round(4))
    print(per_seed.mean().round(4).to_string())
    print(summary.round(3))
    print(f"singles: median norm ratio {np.median(single.stack_norm / single.measured_norm):.3f}, "
          f"median r {single.pearson.median():.3f}, share r<0 {(single.pearson < 0).mean():.2f}")
    fig_overview(per_seed)
    fig_behavior(beh)
    fig_finetuning(per_seed)
    fig_singles(single)


if __name__ == "__main__":
    main()
