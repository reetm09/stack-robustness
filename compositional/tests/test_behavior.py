import numpy as np
import pandas as pd
import pytest

from stack_compositional.behavior import both_orders, behavior_table, fit_betas
from stack_compositional.combine import additive, flip, prompt_only, query_only, weighted

GENES = [f"g{i}" for i in range(60)]
SINGLES = ["A", "B", "C", "D"]
PAIRS = ["A+B", "C+D"]


@pytest.fixture(scope="module")
def singles():
    return pd.DataFrame(np.random.default_rng(1).normal(size=(4, 60)), index=SINGLES, columns=GENES)


@pytest.fixture(scope="module")
def genes():
    return {p: GENES[:40] for p in PAIRS}  # fit on a subset, like top-DE genes


@pytest.fixture(scope="module")
def truth(singles):
    """Measured doubles = plain sum + a real interaction term."""
    r = pd.DataFrame(np.random.default_rng(2).normal(scale=0.5, size=(2, 60)), index=PAIRS, columns=GENES)
    return additive(singles, PAIRS) + r


def _betas(table, pair):
    row = table.set_index("pair").loc[pair]
    return row["beta_prompt"], row["beta_query"]


@pytest.mark.parametrize("make, expected", [
    (prompt_only, (1.0, 0.0)),   # replacement
    (query_only, (0.0, 1.0)),    # preservation
    (additive, (1.0, 1.0)),      # additive
])
def test_reference_behaviours_give_their_betas(singles, genes, make, expected):
    t = behavior_table(make(singles, PAIRS), singles, genes)
    for p in PAIRS:
        np.testing.assert_allclose(_betas(t, p), expected, atol=1e-10)
    np.testing.assert_allclose(t["r2"], 1.0)


def test_buffering_and_order(singles, genes):
    t = behavior_table(weighted(singles, PAIRS, 0.7, 0.4), singles, genes)
    np.testing.assert_allclose(_betas(t, "A+B"), (0.7, 0.4), atol=1e-10)
    # read in the other order, the same prediction has the betas swapped
    flipped = weighted(singles, PAIRS, 0.7, 0.4).rename(index=flip)
    t2 = behavior_table(flipped, singles, genes)
    np.testing.assert_allclose(_betas(t2, "B+A"), (0.4, 0.7), atol=1e-10)


def test_residual_pearson(singles, genes, truth):
    # predicting the truth itself: the residual is recovered perfectly
    t = behavior_table(truth, singles, genes, truth=truth)
    np.testing.assert_allclose(t["residual_pearson"], 1.0)
    # the truth's betas are near (1, 1) because it is sum + independent noise
    assert all(abs(b - 1) < 0.3 for p in PAIRS for b in _betas(t, p))
    # the plain sum has no residual → NaN; replacement's residual (−δ_B) is unrelated to the real one
    assert behavior_table(additive(singles, PAIRS), singles, genes, truth=truth)["residual_pearson"].isna().all()
    rp = behavior_table(prompt_only(singles, PAIRS), singles, genes, truth=truth)["residual_pearson"]
    assert (rp.abs() < 0.5).all()


def test_uses_only_the_given_genes(singles, genes):
    pred = additive(singles, PAIRS)
    pred.loc[:, GENES[40:]] = 1e6  # garbage outside the fitted genes must not matter
    np.testing.assert_allclose(_betas(behavior_table(pred, singles, genes), "A+B"), (1, 1), atol=1e-10)


def test_both_orders_and_reversed_gene_lookup(singles, genes):
    assert both_orders(PAIRS) == ["A+B", "B+A", "C+D", "D+C"]
    t = behavior_table(additive(singles, both_orders(PAIRS)), singles, genes)
    assert len(t) == 4 and (t["n_genes"] == 40).all()


def test_fit_betas_zero_prediction():
    bp, bq, r2 = fit_betas(np.zeros(5), np.arange(5.0), np.ones(5))
    assert (bp, bq) == (0.0, 0.0) and np.isnan(r2)
