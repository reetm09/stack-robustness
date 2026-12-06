"""Ways to predict a double perturbation A+B from the single ones, and the residual (interaction) score.

In short: every function here turns single-gene effects into a guess for the pair.
- **additive**: A's effect + B's effect.
- **prompt_only / query_only**: just A's effect, or just B's. These are the "replacement" and
  "preservation" references.
- **weighted**: w₁·A + w₂·B, with the two weights picked on training pairs only (or, for S-all,
  on the other folds).
- **symmetric**: the average of the two orders, A→B and B→A, of any order-dependent prediction
  (STACK).
- **ridge**: for each gene, a small regression learned from training pairs: how the pair's effect
  relates to the sum and the product of the single effects.
- **residual Pearson**: does a prediction get the part of the pair's effect that is *not* the plain
  sum? 1 = it predicts the interaction perfectly; the additive guess itself has no score.

Technical details:
- "Effect" δ = profile − control mean, a DataFrame of conditions × genes. The predictors return
  effects. `to_profiles(ctrl, effects)` turns them into expression profiles for
  `EvalContext.score`.
- Pairs are condition names "A+B" read **in order** (first gene = prompt/A). `flip("A+B")` = "B+A".
  Norman's condition names are canonical; a reversed order is only a label for the prediction.
- Fitting uses only the `train` pairs passed in; the callers are responsible for passing training
  doubles only (the split files enforce this).
- `ridge`: per gene g, δ_AB[g] ≈ β₀[g] + β₁[g]·(δ_A+δ_B)[g] + β₂[g]·(δ_A·δ_B)[g]. Features are
  standardized per gene (the product is ~1000× smaller than the sum); the intercept is not penalized. One λ is shared by all genes and chosen by k-fold CV over training pairs
  (total squared error), then refit on all training pairs.
- `residual_pearson` = corr(pred − additive, truth − additive) on each pair's top-100 DE genes vs
  rest. That is the same gene set as the shared `pearson_deltactrl_top`, and it is computed with the
  shared `metrics.pearson_delta`. Since MSE(r̂, r) = MSE(δ̂, δ), no residual MSE is reported.
"""

from itertools import product

import numpy as np
import pandas as pd

WEIGHT_GRID = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2)  # PLAN.md "weighted" arm


def genes_of(pair: str) -> tuple[str, str]:
    a, b = pair.split("+")
    return a, b


def flip(pair: str) -> str:
    a, b = genes_of(pair)
    return f"{b}+{a}"


def to_profiles(ctrl: pd.Series, effects: pd.DataFrame) -> pd.DataFrame:
    """Expression profiles = control + effect (for EvalContext.score)."""
    return effects + ctrl.reindex(effects.columns)


def _parts(singles: pd.DataFrame, pairs):
    pairs = list(pairs)
    a = singles.loc[[genes_of(p)[0] for p in pairs]].to_numpy(dtype=float)
    b = singles.loc[[genes_of(p)[1] for p in pairs]].to_numpy(dtype=float)
    return pairs, a, b


def weighted(singles: pd.DataFrame, pairs, w1: float = 1.0, w2: float = 1.0) -> pd.DataFrame:
    """w1·δ_first + w2·δ_second for each pair. `singles` = single-gene effects (conditions × genes)."""
    pairs, a, b = _parts(singles, pairs)
    return pd.DataFrame(w1 * a + w2 * b, index=pairs, columns=singles.columns)


def additive(singles: pd.DataFrame, pairs) -> pd.DataFrame:
    return weighted(singles, pairs, 1.0, 1.0)


def prompt_only(singles: pd.DataFrame, pairs) -> pd.DataFrame:
    return weighted(singles, pairs, 1.0, 0.0)


def query_only(singles: pd.DataFrame, pairs) -> pd.DataFrame:
    return weighted(singles, pairs, 0.0, 1.0)


def _sq_error(pred: pd.DataFrame, truth: pd.DataFrame, gene_weights: dict | None) -> float:
    """Mean over pairs of the (optionally gene-weighted) mean squared error."""
    diff2 = (pred.to_numpy() - truth.loc[pred.index, pred.columns].to_numpy()) ** 2
    if gene_weights is None:
        return float(diff2.mean())
    w = np.stack([np.asarray(gene_weights[p], dtype=float) for p in pred.index])
    return float(((diff2 * w).sum(axis=1) / w.sum(axis=1)).mean())


def fit_weights(singles: pd.DataFrame, truth: pd.DataFrame, train, grid=WEIGHT_GRID,
                gene_weights: dict | None = None) -> tuple[float, float]:
    """(w1, w2) from `grid`² minimising the error of `weighted` on the training pairs.

    `truth` = measured double effects (index includes `train`). `gene_weights` (pair → per-gene
    weights, e.g. Miller's DE weights) turns the error into wMSE; default is plain MSE. Ties go to the
    first grid point in row-major order.
    """
    train = list(train)
    errors = {(w1, w2): _sq_error(weighted(singles, train, w1, w2), truth, gene_weights)
              for w1, w2 in product(grid, grid)}
    return min(errors, key=errors.get)


def crossfit_weights(singles: pd.DataFrame, truth: pd.DataFrame, folds: pd.Series, grid=WEIGHT_GRID,
                     gene_weights: dict | None = None) -> pd.DataFrame:
    """S-all: for each fold, the weights fitted on all other folds. Returns pair → (w1, w2, fold)."""
    rows = {}
    for k in sorted(folds.unique()):
        held = folds.index[folds == k]
        w1, w2 = fit_weights(singles, truth, folds.index[folds != k], grid, gene_weights)
        rows.update({p: (w1, w2, k) for p in held})
    return pd.DataFrame.from_dict(rows, orient="index", columns=["w1", "w2", "fold"])


def weighted_crossfit(singles: pd.DataFrame, pairs, weights: pd.DataFrame) -> pd.DataFrame:
    """`weighted` with each pair's own cross-fitted (w1, w2). Reversed orders use the canonical pair's fold."""
    out = []
    for p in pairs:
        key = p if p in weights.index else flip(p)
        out.append(weighted(singles, [p], weights.loc[key, "w1"], weights.loc[key, "w2"]))
    return pd.concat(out)


def symmetric(pred_ab: pd.DataFrame, pred_ba: pd.DataFrame) -> pd.DataFrame:
    """½[f(A→B) + f(B→A)], indexed like `pred_ab`. `pred_ba` may be indexed "B+A" or "A+B"."""
    ba = pred_ba.rename(index={flip(p): p for p in pred_ab.index}).loc[pred_ab.index, pred_ab.columns]
    return (pred_ab + ba) / 2


def residual(pred: pd.DataFrame, singles: pd.DataFrame) -> pd.DataFrame:
    """r̂ = δ̂_AB − (δ_A + δ_B)."""
    return pred - additive(singles, pred.index)


class Ridge:
    """Per-gene ridge on [δ_A+δ_B, δ_A·δ_B] with an unpenalized intercept; one λ for all genes."""

    def __init__(self, lambdas=tuple(np.logspace(-2, 4, 13)), n_folds: int = 5, seed: int = 0):
        self.lambdas, self.n_folds, self.seed = tuple(lambdas), n_folds, seed

    @staticmethod
    def _features(singles, pairs):
        pairs, a, b = _parts(singles, pairs)
        return np.stack([a + b, a * b], axis=-1)  # pairs × genes × 2

    @staticmethod
    def _solve(X, Y, lam):
        """Per-gene closed form. X: n × g × 2, Y: n × g. Returns (beta g × 2, intercept g) on the raw scale.

        Each feature is standardized per gene before the penalty (as StandardScaler + Ridge would):
        δ_A·δ_B is ~1000× smaller than δ_A+δ_B, so an unscaled shared λ would zero the product term.
        Constant features get coefficient 0.
        """
        mx, my = X.mean(axis=0), Y.mean(axis=0)
        sd = X.std(axis=0)
        scale = np.where(sd > 0, sd, 1.0)
        Xs = np.where(sd > 0, (X - mx) / scale, 0.0)
        G = np.einsum("ngi,ngj->gij", Xs, Xs) + lam * np.eye(2)
        r = np.einsum("ngi,ng->gi", Xs, Y - my)
        beta = np.linalg.solve(G, r[..., None])[..., 0] / scale
        return beta, my - np.einsum("gi,gi->g", mx, beta)

    def fit(self, singles: pd.DataFrame, truth: pd.DataFrame, train) -> "Ridge":
        train = list(train)
        self.genes = list(singles.columns)
        X = self._features(singles, train)
        Y = truth.loc[train, self.genes].to_numpy(dtype=float)
        folds = np.random.default_rng(self.seed).permutation(len(train)) % self.n_folds
        cv = {}
        for lam in self.lambdas:
            err = 0.0
            for k in range(self.n_folds):
                beta, b0 = self._solve(X[folds != k], Y[folds != k], lam)
                pred = np.einsum("ngi,gi->ng", X[folds == k], beta) + b0
                err += float(((pred - Y[folds == k]) ** 2).sum())
            cv[lam] = err
        self.cv_error_ = pd.Series(cv, name="cv_sse")
        self.lam_ = min(cv, key=cv.get)
        self.coef_, self.intercept_ = self._solve(X, Y, self.lam_)
        return self

    def predict(self, singles: pd.DataFrame, pairs) -> pd.DataFrame:
        X = self._features(singles[self.genes], pairs)
        pred = np.einsum("ngi,gi->ng", X, self.coef_) + self.intercept_
        return pd.DataFrame(pred, index=list(pairs), columns=self.genes)


def pair_features(embeddings: pd.DataFrame, pairs) -> np.ndarray:
    """[e_A + e_B, e_A ⊙ e_B] per pair (pairs × 2d). Order-free: A+B and B+A give the same row."""
    pairs, a, b = _parts(embeddings, pairs)
    return np.concatenate([a + b, a * b], axis=1)


class EmbeddingRidge:
    """Frozen-embedding head (proposal §adaptation levels): ridge from single-gene embeddings to δ_AB.

    In short: each single perturbation is summarised by STACK's embedding of its cells (one
    1,600-number vector per gene). A ridge regression learns, from training pairs, to map the pair's
    two embeddings to the pair's effect on every gene. STACK itself is not changed.

    Technical: features = `pair_features` (sum and elementwise product), standardized on training
    pairs (constant features dropped to 0); one multi-output ridge with an unpenalized intercept,
    solved by SVD so all λ share one decomposition; one λ for all genes, by k-fold CV (total squared
    error). `embeddings` can be any per-condition feature table (conditions × features), so the
    tests use synthetic ones and step 6 passes the mean-pooled STACK cell embeddings.
    """

    def __init__(self, lambdas=tuple(np.logspace(-2, 5, 15)), n_folds: int = 5, seed: int = 0):
        self.lambdas, self.n_folds, self.seed = tuple(lambdas), n_folds, seed

    @staticmethod
    def _fit_svd(X, Y):
        mx, sd, my = X.mean(axis=0), X.std(axis=0), Y.mean(axis=0)
        scale = np.where(sd > 0, sd, 1.0)
        Xs = np.where(sd > 0, (X - mx) / scale, 0.0)
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        return (mx, scale, sd > 0, my, U.T @ (Y - my), s, Vt)

    @staticmethod
    def _coef(state, lam):
        mx, scale, keep, my, UtY, s, Vt = state
        beta = (Vt.T * (s / (s ** 2 + lam))) @ UtY / scale[:, None]  # features × genes, raw scale
        beta[~keep] = 0.0
        return beta, my - mx @ beta

    def fit(self, embeddings: pd.DataFrame, truth: pd.DataFrame, train, genes=None) -> "EmbeddingRidge":
        train = list(train)
        self.genes = list(genes if genes is not None else truth.columns)
        self.embeddings = embeddings
        X = pair_features(embeddings, train)
        Y = truth.loc[train, self.genes].to_numpy(dtype=float)
        folds = np.random.default_rng(self.seed).permutation(len(train)) % self.n_folds
        cv = dict.fromkeys(self.lambdas, 0.0)
        for k in range(self.n_folds):
            state = self._fit_svd(X[folds != k], Y[folds != k])
            for lam in self.lambdas:
                beta, b0 = self._coef(state, lam)
                cv[lam] += float(((X[folds == k] @ beta + b0 - Y[folds == k]) ** 2).sum())
        self.cv_error_ = pd.Series(cv, name="cv_sse")
        self.lam_ = min(cv, key=cv.get)
        self.coef_, self.intercept_ = self._coef(self._fit_svd(X, Y), self.lam_)
        return self

    def predict(self, pairs, embeddings: pd.DataFrame | None = None) -> pd.DataFrame:
        X = pair_features(self.embeddings if embeddings is None else embeddings, pairs)
        return pd.DataFrame(X @ self.coef_ + self.intercept_, index=list(pairs), columns=self.genes)


def residual_pearson_scores(ctx, predictions: dict, top_n: int = 100) -> pd.DataFrame:
    """Long rows (panel, model, perturbation, metric="residual_pearson", value, gap_closed=NaN).

    `predictions`: name → expression profiles (as passed to `ctx.score`); the context's own
    baselines are scored too. The reference is `ctx.baselines["additive"]` (control + measured
    single effects), so the additive row is constant and gets NaN.
    """
    from stack_robustness.metrics import pearson_delta
    from stack_robustness.scoring import _top_mask

    add = ctx.baselines["additive"]
    models = {**ctx.baselines, **predictions}
    rows = []
    for panel, cols in ctx.panels.items():
        for p in ctx.truth.index:
            dr = ctx.de_vs_rest[p].reindex(cols)
            top = _top_mask(dr["pval_adj"].to_numpy(), dr["score"].to_numpy(), top_n)
            t = ctx.truth.loc[p, cols].to_numpy()[top]
            ref = add.loc[p, cols].to_numpy()[top]
            for name, pred in models.items():
                v = pearson_delta(pred.loc[p, cols].to_numpy()[top], t, ref)
                rows.append((panel, name, p, "residual_pearson", v, np.nan))
    return pd.DataFrame(rows, columns=["panel", "model", "perturbation", "metric", "value", "gap_closed"])
