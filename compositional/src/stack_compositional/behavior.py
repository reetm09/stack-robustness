"""What does a prediction do with its two inputs? (Q2: replacement / preservation / additive / interaction)

In short: STACK is shown cells with gene A switched on (the prompt) and cells with gene B switched
on (the query), and predicts A+B. This module measures how much of A's effect and how much of B's
effect ends up in a prediction, and whether it also gets the part of A+B that is not a simple sum.
- β_prompt ≈ 1, β_query ≈ 0: it copied the prompt ("replacement").
- β_prompt ≈ 0, β_query ≈ 1: it kept the query as it was ("preservation").
- β_prompt ≈ 1, β_query ≈ 1: it added the two ("additive").
- both below 1: a dampened sum ("buffering"); above 1: amplified ("synergy").
- residual Pearson: does the leftover (prediction minus the plain sum) match the real leftover?
  High = it captured the interaction.
We only report these numbers; no labels are assigned (Reet's decision, 2026-12-06). See the
"Note for later" in PLAN.md (Behaviour section) for example values of each type.

The same fit on the *measured* A+B gives the reference: Norman et al.'s c₁, c₂ for that pair.

Technical details:
- Per pair-order, ordinary least squares without an intercept, on that pair's top-n DE genes:
  δ̂_AB ≈ β_P·δ_prompt + β_Q·δ_query. This is Norman's per-pair model δ_AB = c₁δ_A + c₂δ_B.
  (`additivity.specific_epistasis_fit` is the joint version with a shared gene offset ε. That one is
  for grouping pairs, this one is for describing one prediction.)
- `r2` = 1 − SS_res / SS_tot (uncentered, matching the no-intercept fit): how much of the
  prediction the two single effects explain.
- `residual_pearson` = corr(δ̂ − (δ_A+δ_B), δ − (δ_A+δ_B)) on the same genes, via the shared
  `metrics.pearson_delta`. It is NaN when the prediction *is* the plain sum (no residual).
- Gene sets: `top_de_genes(ctx)` = the n genes with the smallest adjusted p-value in the context's
  DE-vs-rest table (ties by |score|), the same rule as the shared top-gene metrics, n = 200 here.
  The gene set belongs to the pair, not the order, so A→B and B→A use the same genes.
- Pair names are read in order: "A+B" means prompt A, query B (`combine` convention).
"""

import numpy as np
import pandas as pd

from .combine import flip, genes_of


def fit_betas(pred, prompt, query) -> tuple[float, float, float]:
    """(β_prompt, β_query, r2) from least squares pred ≈ β_P·prompt + β_Q·query (no intercept)."""
    y = np.asarray(pred, dtype=float)
    X = np.column_stack([np.asarray(prompt, dtype=float), np.asarray(query, dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ss_tot = float(y @ y)
    r2 = 1.0 - float(((y - X @ beta) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    return float(beta[0]), float(beta[1]), r2


def _genes_for(pair: str, genes: dict):
    return genes[pair] if pair in genes else genes[flip(pair)]


def behavior_table(pred: pd.DataFrame, singles: pd.DataFrame, genes: dict,
                   truth: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per pair-order in `pred`.

    `pred`: predicted effects δ̂ (index "prompt+query", columns genes). `singles`: measured single
    effects. `genes`: pair → gene list to fit on (either order as key). `truth`: measured double
    effects, indexed by the canonical pair name; needed for residual Pearson.
    Columns: pair, prompt, query, beta_prompt, beta_query, r2, residual_pearson, n_genes.
    """
    from stack_robustness.metrics import pearson_delta

    rows = []
    for p in pred.index:
        a, b = genes_of(p)
        g = list(_genes_for(p, genes))
        da, db = singles.loc[a, g].to_numpy(float), singles.loc[b, g].to_numpy(float)
        y = pred.loc[p, g].to_numpy(float)
        bp, bq, r2 = fit_betas(y, da, db)
        rp = np.nan
        if truth is not None:
            key = p if p in truth.index else flip(p)
            rp = float(pearson_delta(y, truth.loc[key, g].to_numpy(float), da + db))  # NaN if no residual
        rows.append((p, a, b, bp, bq, r2, rp, len(g)))
    return pd.DataFrame(rows, columns=["pair", "prompt", "query", "beta_prompt", "beta_query", "r2",
                                       "residual_pearson", "n_genes"])


def both_orders(pairs) -> list[str]:
    """["A+B", "B+A", ...]: every pair in both prompt/query orders (S-all has 131 → 262)."""
    return [q for p in pairs for q in (p, flip(p))]


def top_de_genes(ctx, panel: str = "hvg2000", n: int = 200) -> dict:
    """pair → its top-n DE-vs-rest genes within `panel` (smallest adjusted p, ties by |score|)."""
    from stack_robustness.scoring import _top_mask

    cols = ctx.panels[panel]
    out = {}
    for p in ctx.truth.index:
        dr = ctx.de_vs_rest[p].reindex(cols)
        mask = _top_mask(dr["pval_adj"].to_numpy(), dr["score"].to_numpy(), n)
        out[p] = [c for c, m in zip(cols, mask) if m]
    return out
