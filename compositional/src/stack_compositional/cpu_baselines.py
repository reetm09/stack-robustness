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
"""

import pandas as pd

from .combine import Ridge, crossfit_weights, fit_weights, prompt_only, query_only, weighted, weighted_crossfit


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
