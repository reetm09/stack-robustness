import numpy as np
import pandas as pd
import pytest

from stack_compositional.combine import (
    Ridge, additive, crossfit_weights, fit_weights, flip, prompt_only, query_only, residual, symmetric,
    to_profiles, weighted, weighted_crossfit,
)

GENES = [f"g{i}" for i in range(50)]
SINGLES = [f"S{i}" for i in range(12)]


@pytest.fixture(scope="module")
def singles():
    return pd.DataFrame(np.random.default_rng(0).normal(size=(12, 50)), index=SINGLES, columns=GENES)


@pytest.fixture(scope="module")
def pairs():
    return [f"{a}+{b}" for i, a in enumerate(SINGLES) for b in SINGLES[i + 1:]]  # 66


def test_weighted_one_one_is_additive_and_the_one_sided_arms(singles, pairs):
    add = additive(singles, pairs)
    pd.testing.assert_frame_equal(weighted(singles, pairs, 1.0, 1.0), add)
    np.testing.assert_allclose(add.loc["S0+S1"], singles.loc["S0"] + singles.loc["S1"])
    np.testing.assert_allclose(prompt_only(singles, ["S0+S1"]).loc["S0+S1"], singles.loc["S0"])
    np.testing.assert_allclose(query_only(singles, ["S0+S1"]).loc["S0+S1"], singles.loc["S1"])
    np.testing.assert_allclose(prompt_only(singles, ["S1+S0"]).loc["S1+S0"], singles.loc["S1"])  # order matters


def test_residual_of_additive_is_zero(singles, pairs):
    assert np.abs(residual(additive(singles, pairs), singles).to_numpy()).max() == 0.0


def test_symmetric_of_identical_inputs_is_the_input_and_averages_orders(singles, pairs):
    pred = additive(singles, pairs)
    pd.testing.assert_frame_equal(symmetric(pred, pred), pred)
    ab, ba = prompt_only(singles, pairs), prompt_only(singles, [flip(p) for p in pairs])
    pd.testing.assert_frame_equal(symmetric(ab, ba), additive(singles, pairs) / 2)


def test_fit_weights_recovers_true_weights_on_the_grid(singles, pairs):
    truth = weighted(singles, pairs, 0.7, 0.3)
    assert fit_weights(singles, truth, pairs[:40]) == (0.7, 0.3)
    uniform = {p: np.ones(50) for p in pairs}  # wMSE with flat weights = MSE
    assert fit_weights(singles, truth, pairs[:40], gene_weights=uniform) == (0.7, 0.3)


def test_crossfit_never_uses_a_pairs_own_fold(singles, pairs):
    truth = weighted(singles, pairs, 0.5, 0.9)
    folds = pd.Series(np.arange(len(pairs)) % 3, index=pairs)
    # poison fold 0's truth: if fold 0 helped choose its own weights, they would move
    poisoned = truth.copy()
    poisoned.loc[folds.index[folds == 0]] = 100 * weighted(singles, folds.index[folds == 0], 1.2, 1.2)
    w = crossfit_weights(singles, poisoned, folds)
    assert tuple(w.loc[folds.index[folds == 0][0], ["w1", "w2"]]) == (0.5, 0.9)
    assert set(w.index) == set(pairs) and (w["fold"] == folds.reindex(w.index)).all()
    pred = weighted_crossfit(singles, ["S1+S0"], w)  # reversed order: uses S0+S1's fold weights
    np.testing.assert_allclose(pred.loc["S1+S0"], 0.5 * singles.loc["S1"] + 0.9 * singles.loc["S0"])


def test_ridge_recovers_additive_coefficients(singles, pairs):
    truth = additive(singles, pairs) + 0.2  # β1 = 1, β2 = 0, β0 = 0.2 for every gene
    model = Ridge().fit(singles, truth, pairs[:50])
    np.testing.assert_allclose(model.coef_[:, 0], 1.0, atol=1e-2)
    np.testing.assert_allclose(model.coef_[:, 1], 0.0, atol=1e-2)
    np.testing.assert_allclose(model.intercept_, 0.2, atol=1e-2)
    np.testing.assert_allclose(model.predict(singles, pairs[50:]), truth.loc[pairs[50:]], atol=1e-2)


def test_ridge_learns_an_interaction_term_and_picks_lambda_by_cv(singles, pairs):
    a, b = (singles.loc[[p.split("+")[i] for p in pairs]].to_numpy() for i in (0, 1))
    truth = pd.DataFrame(0.8 * (a + b) - 0.5 * a * b, index=pairs, columns=GENES)
    noisy = truth + np.random.default_rng(1).normal(scale=0.05, size=truth.shape)
    model = Ridge().fit(singles, noisy, pairs[:50])
    np.testing.assert_allclose(np.median(model.coef_, axis=0), [0.8, -0.5], atol=0.05)
    assert model.lam_ in model.lambdas and len(model.cv_error_) == len(model.lambdas)


def test_to_profiles_adds_control(singles):
    ctrl = pd.Series(2.0, index=GENES)
    np.testing.assert_allclose(to_profiles(ctrl, singles).to_numpy(), singles.to_numpy() + 2.0)


def test_residual_pearson_on_a_real_context():
    """Built with the same toy data as test_contexts: additive is NaN, truth itself scores 1."""
    import anndata as ad

    from stack_compositional.combine import residual_pearson_scores
    from stack_compositional.contexts import build_context

    conditions = ["control", "A", "B", "C", "A+B", "A+C", "B+C"]
    genes = [f"g{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    cond = np.repeat(conditions, 24)
    X = rng.gamma(2.0, 0.5, size=(len(cond), len(genes)))
    for i, c in enumerate(conditions[1:]):
        X[cond == c, i] += 3.0
    obs = pd.DataFrame({"condition": cond}, index=[f"cell{i}" for i in range(len(cond))])
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    halves = pd.Series(np.tile(["first", "second"], len(cond) // 2), index=obs.index)
    ctx = build_context(adata, ["A+C", "B+C"], ["A", "B", "C", "A+B"], halves, n_hvg=10)

    out = residual_pearson_scores(ctx, {"oracle": ctx.truth}, top_n=10)
    val = out.set_index(["panel", "model", "perturbation"])["value"]
    assert set(out["metric"]) == {"residual_pearson"}
    assert val.xs("additive", level="model").isna().all()
    np.testing.assert_allclose(val.xs("oracle", level="model"), 1.0)


def test_embedding_ridge_recovers_a_linear_map_and_is_order_free(pairs):
    from stack_compositional.combine import EmbeddingRidge, pair_features

    rng = np.random.default_rng(2)
    emb = pd.DataFrame(rng.normal(size=(12, 8)), index=SINGLES)       # 8-d synthetic "embeddings"
    W = rng.normal(size=(16, 50))                                      # true map: features -> genes
    truth = pd.DataFrame(pair_features(emb, pairs) @ W + 0.1, index=pairs, columns=GENES)
    model = EmbeddingRidge().fit(emb, truth, pairs[:50])
    held = pairs[50:]
    np.testing.assert_allclose(model.predict(held), truth.loc[held], atol=0.05 * np.abs(truth.to_numpy()).max())
    pd.testing.assert_frame_equal(model.predict(["S1+S0"]).rename(index={"S1+S0": "S0+S1"}),
                                  model.predict(["S0+S1"]))
    assert model.lam_ == min(model.lambdas)  # noiseless: CV picks the least shrinkage


def test_embedding_ridge_shrinks_to_the_training_mean_on_noise(pairs):
    from stack_compositional.combine import EmbeddingRidge

    rng = np.random.default_rng(3)
    emb = pd.DataFrame(rng.normal(size=(12, 8)), index=SINGLES)
    truth = pd.DataFrame(rng.normal(size=(len(pairs), 50)), index=pairs, columns=GENES)  # unrelated
    model = EmbeddingRidge().fit(emb, truth, pairs[:50])
    assert model.lam_ >= 100  # CV prefers heavy shrinkage when embeddings carry no signal
