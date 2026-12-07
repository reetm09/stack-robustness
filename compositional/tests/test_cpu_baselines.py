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
