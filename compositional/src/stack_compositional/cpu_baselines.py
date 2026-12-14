"""The non-STACK methods for one split: fit on training pairs, predict the held-out pairs (step 5.3).

In short: for each split this produces the predictions of the simple methods, which are then scored
like any model.
- **S-gene and S-shared** (they have training pairs):
  - `weighted`: w₁·A + w₂·B, with the two weights picked on the training pairs;
  - `ridge`: the per-gene regression on the sum and product of the single effects, learned on the
    training pairs.
- **S-all** (no training pairs):
  - `weighted`, with each pair's weights picked on the *other* 4 folds (cross-fitting);
  - `prompt_only` (= A's effect, the "replacement" reference);
  - `query_only` (= B's effect, the "preservation" reference).
- `additive` needs no fitting and is already one of the context's baselines.

Technical details:
- Inputs:
  - `effects` = every condition's all-cell profile minus control (`scripts/cache_profiles.py`);
  - singles are the rows without "+";
  - fitting targets are the training doubles' rows.
- Held-out rows of `effects` are never read by the fitting code (`tests/test_cpu_baselines.py`
  poisons them to check this).
- Settings are chosen on the HVG panel (picked from training and control cells only):
  - `weighted`'s two weights minimise the plain MSE over the HVG genes;
  - `ridge`'s λ is chosen by CV on the HVG genes, then the per-gene coefficients are fitted for
    every gene with that λ, so one prediction covers both panels.

  Choosing on all 11,789 genes would let thousands of genes that barely move drive the choice.
- Returns effects; `combine.to_profiles(ctrl, ·)` turns them into profiles for `EvalContext.score`.
- `predict_embed_ridge` (`stack_embed_ridge`, item 12, decision D4) is the frozen-embedding head:
  ridge from the pair's two STACK single-gene embeddings (control-subtracted, saved by the S-all
  frozen run) to the pair's effect. It follows ridge's rule: λ by CV on the HVG genes, then every
  gene fitted with that λ. Training pairs only, so not on S-all.
- `predict_weighted_stack` (`weighted_stack`, item 14; S-all only) is PLAN.md's `weighted` as written:
  w_A·δ̂_A + w_B·δ̂_B with δ̂_X = **STACK's own** prediction of gene X's effect
  (`stack_single_effects`: diff − query = gen(X) − gen(control), from the S-all frozen run), instead of
  the measured single effects that the `weighted` row uses. The weights are cross-fitted exactly like
  `weighted` (each fold's (w_A, w_B) chosen on the other 4 folds' measured double effects, plain MSE on
  the HVG genes), so the two rows differ only in where the single-gene effects come from.
"""

import pandas as pd

from .combine import EmbeddingRidge, Ridge, crossfit_weights, fit_weights, prompt_only, query_only, weighted, weighted_crossfit


def singles_of(effects: pd.DataFrame) -> pd.DataFrame:
    return effects.loc[[c for c in effects.index if "+" not in c and c != "control"]]


def predict_split(effects: pd.DataFrame, held, train_doubles, fit_genes,
                  folds: pd.Series | None = None) -> tuple[dict, dict]:
    """(predictions name → effects held × genes, fitted settings for the log).

    `train_doubles` empty and `folds` given → S-all mode (cross-fitted weighted + one-sided arms).
    """
    held, train_doubles, fit_genes = list(held), list(train_doubles), list(fit_genes)
    singles = singles_of(effects)
    preds, info = {}, {}
    if folds is not None:
        # cross-fit: each fold's weights are chosen on the other folds' truth only
        w = crossfit_weights(singles[fit_genes], effects.loc[list(folds.index), fit_genes], folds)
        preds["weighted"] = weighted_crossfit(singles, held, w)
        preds["prompt_only"] = prompt_only(singles, held)
        preds["query_only"] = query_only(singles, held)
        info["weights_by_fold"] = w.groupby("fold")[["w1", "w2"]].first().to_dict("index")
        return preds, info
    if not train_doubles:
        raise ValueError("a split without training doubles needs `folds` (S-all mode)")
    truth_train = effects.loc[train_doubles]
    w1, w2 = fit_weights(singles[fit_genes], truth_train[fit_genes], train_doubles)
    preds["weighted"] = weighted(singles, held, w1, w2)
    lam = Ridge().fit(singles[fit_genes], truth_train[fit_genes], train_doubles).lam_
    ridge = Ridge(lambdas=(lam,)).fit(singles, truth_train, train_doubles)
    preds["ridge"] = ridge.predict(singles, held)
    info.update(w1=w1, w2=w2, ridge_lambda=float(lam), n_train_doubles=len(train_doubles))
    return preds, info


def stack_single_effects(singles_pred: dict) -> pd.DataFrame:
    """STACK's predicted single-gene effects δ̂_X (genes × panel genes) from `load_run(...)["singles"]`.

    diff = query + gen(X) − gen(control) with paired seeds, so diff − query = gen(X) − gen(control):
    the main ("diff", D3) output with the control query's own profile removed.
    """
    diff, query = singles_pred["diff"], singles_pred["query"]
    return diff - query.loc[diff.index, diff.columns]


def predict_weighted_stack(stack_singles: pd.DataFrame, effects: pd.DataFrame, held, folds: pd.Series,
                           fit_genes) -> tuple[pd.DataFrame, dict]:
    """(`weighted_stack` effects held × genes, weights by fold). S-all mode only (needs `folds`).

    The weights are fitted against the measured double effects of the other folds' pairs; each
    held pair's own fold is never read.
    """
    held, fit_genes = list(held), list(fit_genes)
    missing = sorted({g for p in held for g in p.split("+")} - set(stack_singles.index))
    if missing:
        raise ValueError(f"no STACK single-gene prediction for {missing[:5]}")
    stack_singles = stack_singles[list(effects.columns)]
    w = crossfit_weights(stack_singles[fit_genes], effects.loc[list(folds.index), fit_genes], folds)
    info = {"weighted_stack_weights_by_fold": w.groupby("fold")[["w1", "w2"]].first().to_dict("index")}
    return weighted_crossfit(stack_singles, held, w), info


def predict_embed_ridge(effects: pd.DataFrame, embeddings: pd.DataFrame, held, train_doubles, fit_genes,
                        lambdas=None) -> tuple[pd.DataFrame, dict]:
    """(`stack_embed_ridge` effects held × genes, fitted settings). Reads only training doubles' effects."""
    held, train_doubles, fit_genes = list(held), list(train_doubles), list(fit_genes)
    if not train_doubles:
        raise ValueError("stack_embed_ridge needs training doubles (not available on S-all)")
    genes_needed = {g for p in held + train_doubles for g in p.split("+")}
    missing = sorted(genes_needed - set(embeddings.index))
    if missing:
        raise ValueError(f"no STACK embedding for {missing[:5]}")
    truth_train = effects.loc[train_doubles]
    kw = {} if lambdas is None else {"lambdas": tuple(lambdas)}
    chooser = EmbeddingRidge(**kw).fit(embeddings, truth_train, train_doubles, genes=fit_genes)
    lam = chooser.lam_
    model = EmbeddingRidge(lambdas=(lam,)).fit(embeddings, truth_train, train_doubles, genes=list(effects.columns))
    grid = chooser.lambdas
    info = {"embed_ridge_lambda": float(lam), "embed_ridge_lambda_at_grid_edge": bool(lam in (min(grid), max(grid))),
            "embed_n_train_doubles": len(train_doubles), "embed_dim": int(embeddings.shape[1])}
    return model.predict(held), info
