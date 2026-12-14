import numpy as np
import pandas as pd
import pytest

from stack_compositional.combine import additive, weighted
from stack_compositional.cpu_baselines import predict_split

GENES = [f"g{i}" for i in range(80)]
SINGLES = [f"S{i}" for i in range(14)]
PAIRS = [f"{a}+{b}" for i, a in enumerate(SINGLES) for b in SINGLES[i + 1:]]  # 91
HELD, TRAIN = PAIRS[:25], PAIRS[25:]
FIT = GENES[:30]


@pytest.fixture(scope="module")
def effects():
    rng = np.random.default_rng(0)
    s = pd.DataFrame(rng.normal(size=(14, 80)), index=SINGLES, columns=GENES)
    d = weighted(s, PAIRS, 0.7, 0.9) + rng.normal(scale=0.05, size=(91, 80))
    ctrl = pd.DataFrame(np.zeros((1, 80)), index=["control"], columns=GENES)
    return pd.concat([ctrl, s, d])


def _poison(effects, rows):
    bad = effects.copy()
    bad.loc[rows] = 1e3 * np.random.default_rng(9).normal(size=(len(rows), effects.shape[1]))
    return bad


def test_training_mode_never_reads_held_out_truth(effects):
    clean, info = predict_split(effects, HELD, TRAIN, FIT)
    dirty, info2 = predict_split(_poison(effects, HELD), HELD, TRAIN, FIT)
    assert set(clean) == {"weighted", "ridge"} and info == info2
    for name in clean:
        pd.testing.assert_frame_equal(clean[name], dirty[name])
    assert (info["w1"], info["w2"]) == (0.7, 0.9)  # recovers the true weights
    assert clean["ridge"].shape == (25, 80)  # fitted on FIT genes, predicts every gene


def test_sall_mode_crossfit_never_uses_own_fold(effects):
    folds = pd.Series(np.arange(len(PAIRS)) % 5, index=PAIRS)
    clean, _ = predict_split(effects, PAIRS, [], FIT, folds=folds)
    assert set(clean) == {"weighted", "prompt_only", "query_only"}
    fold0 = list(folds.index[folds == 0])
    dirty, _ = predict_split(_poison(effects, fold0), PAIRS, [], FIT, folds=folds)
    # fold 0's own predictions are unchanged; other folds may change (they trained on fold 0)
    pd.testing.assert_frame_equal(clean["weighted"].loc[fold0], dirty["weighted"].loc[fold0])
    np.testing.assert_allclose(clean["prompt_only"].loc["S0+S1"], effects.loc["S0"])
    np.testing.assert_allclose(clean["query_only"].loc["S0+S1"], effects.loc["S1"])


def test_no_training_doubles_without_folds_is_an_error(effects):
    with pytest.raises(ValueError):
        predict_split(effects, HELD, [], FIT)


def test_deterministic(effects):
    a, _ = predict_split(effects, HELD, TRAIN, FIT)
    b, _ = predict_split(effects, HELD, TRAIN, FIT)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])
    assert not np.allclose(a["weighted"], additive(effects.loc[SINGLES], HELD))


# --- stack_embed_ridge (item 12) ---------------------------------------------------------------------

from stack_compositional.cpu_baselines import predict_embed_ridge  # noqa: E402


@pytest.fixture(scope="module")
def embeddings(effects):
    # a stand-in for STACK's embedding that keeps each single's information: its own effect plus noise
    # (a random low-dimensional projection would lose it, and nothing could be learned)
    rng = np.random.default_rng(1)
    return pd.DataFrame(effects.loc[SINGLES].to_numpy() + rng.normal(scale=0.1, size=(14, 80)), index=SINGLES)


def test_embed_ridge_never_reads_held_out_truth(effects, embeddings):
    clean, info = predict_embed_ridge(effects, embeddings, HELD, TRAIN, FIT)
    dirty, info2 = predict_embed_ridge(_poison(effects, HELD), embeddings, HELD, TRAIN, FIT)
    pd.testing.assert_frame_equal(clean, dirty)
    assert info == info2 and clean.shape == (25, 80) and list(clean.index) == HELD
    assert {"embed_ridge_lambda", "embed_ridge_lambda_at_grid_edge", "embed_n_train_doubles"} <= set(info)


def test_embed_ridge_learns_something(effects, embeddings):
    pred, _ = predict_embed_ridge(effects, embeddings, HELD, TRAIN, FIT)
    truth = effects.loc[HELD]
    err = float(((pred - truth) ** 2).to_numpy().mean())
    assert err < float(((truth - truth.mean()) ** 2).to_numpy().mean())  # beats predicting the mean


def test_embed_ridge_needs_training_pairs_and_embeddings(effects, embeddings):
    with pytest.raises(ValueError, match="training doubles"):
        predict_embed_ridge(effects, embeddings, HELD, [], FIT)
    with pytest.raises(ValueError, match="no STACK embedding"):
        predict_embed_ridge(effects, embeddings.drop(index="S0"), HELD, TRAIN, FIT)


def _score_cpu():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("score_cpu", Path(__file__).parents[1] / "scripts/score_cpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_merge_replaces_only_the_new_models_rows():
    cols = ["panel", "model", "perturbation", "metric", "value", "gap_closed", "truth"]
    row = lambda m, metric, v: ["hvg2000", m, "A+B", metric, v, 0.0, "halves"]  # noqa: E731
    old = pd.DataFrame([row("additive", "wmse", 1.0), row("ridge", "wmse", 2.0), row("ridge", "residual_pearson", 0.2),
                        row("stack_frozen", "residual_pearson", 0.3), row("stack_embed_ridge", "wmse", 9.0)], columns=cols)
    new = pd.DataFrame([row("stack_embed_ridge", "wmse", 3.0), row("stack_embed_ridge", "residual_pearson", 0.4),
                        row("additive", "residual_pearson", np.nan)], columns=cols)
    merge = _score_cpu().merge_scores
    once = merge(old, new, ["stack_embed_ridge"])
    got = once.set_index(["model", "metric"])["value"]
    assert got[("ridge", "wmse")] == 2.0 and got[("ridge", "residual_pearson")] == 0.2
    assert got[("stack_frozen", "residual_pearson")] == 0.3 and got[("stack_embed_ridge", "wmse")] == 3.0
    assert len(once) == 7
    twice = merge(once, new, ["stack_embed_ridge"])
    pd.testing.assert_frame_equal(once.reset_index(drop=True), twice.reset_index(drop=True))


# --- weighted_stack (item 14, S-all only) -------------------------------------------------------------

from stack_compositional.cpu_baselines import predict_weighted_stack, stack_single_effects  # noqa: E402


def _folds():
    return pd.Series(np.arange(len(PAIRS)) % 5, index=PAIRS)


def test_weighted_stack_with_measured_singles_equals_weighted(effects):
    folds = _folds()
    ref, info = predict_split(effects, PAIRS, [], FIT, folds=folds)
    got, winfo = predict_weighted_stack(effects.loc[SINGLES], effects, PAIRS, folds, FIT)
    pd.testing.assert_frame_equal(got, ref["weighted"])
    assert winfo["weighted_stack_weights_by_fold"] == info["weights_by_fold"]


def test_weighted_stack_never_uses_own_fold(effects):
    folds = _folds()
    rng = np.random.default_rng(3)
    stack_singles = effects.loc[SINGLES] + rng.normal(scale=0.3, size=(14, 80))
    clean, _ = predict_weighted_stack(stack_singles, effects, PAIRS, folds, FIT)
    fold0 = list(folds.index[folds == 0])
    dirty, _ = predict_weighted_stack(stack_singles, _poison(effects, fold0), PAIRS, folds, FIT)
    pd.testing.assert_frame_equal(clean.loc[fold0], dirty.loc[fold0])
    assert not np.allclose(clean.drop(index=fold0), dirty.drop(index=fold0))  # other folds did read fold 0


def test_weighted_stack_needs_every_single(effects):
    with pytest.raises(ValueError, match="no STACK single-gene prediction"):
        predict_weighted_stack(effects.loc[SINGLES].drop(index="S0"), effects, PAIRS, _folds(), FIT)


def test_stack_single_effects_is_diff_minus_query():
    rng = np.random.default_rng(4)
    diff = pd.DataFrame(rng.normal(size=(3, 5)), index=["A", "B", "C"], columns=list("vwxyz"))
    query = pd.DataFrame(rng.normal(size=(4, 6)), index=["A", "B", "C", "control"], columns=list("vwxyzq"))
    got = stack_single_effects({"diff": diff, "query": query})
    pd.testing.assert_frame_equal(got, diff - query.loc[diff.index, diff.columns])
    assert list(got.columns) == list("vwxyz")
