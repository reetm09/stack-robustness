"""stack_run with a fake STACK: no checkpoint, no GPU, no torch model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from stack_compositional.stack_run import (
    CONTROL, draw_seed, effect_embeddings, load_run, predict_pairs, predict_singles, save_run,
)

GENES = [f"g{i}" for i in range(6)]
PANEL = GENES[:4]


@dataclass
class FakeCells:
    counts: sparse.csr_matrix
    library: np.ndarray
    condition: np.ndarray
    genes: list


@pytest.fixture(scope="module")
def cells():
    rng = np.random.default_rng(0)
    conds, blocks = [], []
    for c, level in [(CONTROL, 1.0), ("A", 2.0), ("B", 3.0), ("C", 5.0)]:
        blocks.append(rng.poisson(level, size=(20, 6)).astype(float))
        conds += [c] * 20
    X = np.vstack(blocks)
    return FakeCells(sparse.csr_matrix(X), X.sum(axis=1), np.array(conds), GENES)


@pytest.fixture(scope="module")
def pools(cells):
    out = {}
    for c in (CONTROL, "A", "B", "C"):
        rows = np.flatnonzero(cells.condition == c)
        out[(c, "adapt")], out[(c, "infer")] = rows[:10], rows[10:]
    return out


SEEDS = []


def fake_generate(model, prompt, query, genes, genelist_path, num_steps, seed, batch_size):
    """Generated = query × (prompt's mean count) + a shift that depends only on the seed."""
    SEEDS.append(seed)
    k = float(np.asarray(prompt.mean()))
    return sparse.csr_matrix(query.toarray() * k + seed)


def fake_profile(counts, library, genes, panel):
    """Linear stand-in for mean_log_profile: mean count per panel gene."""
    cols = [genes.index(g) for g in panel]
    return pd.Series(np.asarray(sparse.csr_matrix(counts)[:, cols].mean(axis=0)).ravel(), index=panel)


FAKES = dict(generate=fake_generate, mean_log_profile=fake_profile)


def _mean(cells, rows):
    return np.asarray(cells.counts[rows].mean(axis=0)).ravel()


def test_pairs_both_orders_raw_diff_query(cells, pools):
    out = predict_pairs(None, cells, pools, ["A+B", "B+A"], "genes.txt", PANEL, draws=2, log=lambda m: None, **FAKES)
    assert set(out) == {"raw", "diff", "query"}
    for k in out:
        assert list(out[k].index) == ["A+B", "B+A"] and list(out[k].columns) == PANEL
    qB = _mean(cells, pools[("B", "infer")])[:4]
    kA = float(cells.counts[pools[("A", "infer")]].mean())
    kC = float(cells.counts[pools[(CONTROL, "infer")]].mean())
    # query = the query's own observed profile (the preservation floor)
    np.testing.assert_allclose(out["query"].loc["A+B"], qB)
    # diff = observed + (gen with prompt − gen with control prompt): the seed shift cancels exactly
    np.testing.assert_allclose(out["diff"].loc["A+B"], qB + qB * kA - qB * kC)
    # raw keeps the shift: median over draws of qB·kA + seed
    np.testing.assert_allclose(out["raw"].loc["A+B"], qB * kA + np.median([draw_seed(0), draw_seed(1)]))
    assert not np.allclose(out["diff"].loc["A+B"], out["diff"].loc["B+A"])  # order matters


def test_seeds_are_paired_between_prompt_and_control(cells, pools):
    SEEDS.clear()
    predict_pairs(None, cells, pools, ["A+B"], "genes.txt", PANEL, draws=3, log=lambda m: None, **FAKES)
    assert SEEDS == [draw_seed(0)] * 2 + [draw_seed(1)] * 2 + [draw_seed(2)] * 2  # prompt, control per draw


def test_only_infer_cells_are_used(cells, pools):
    """Poisoning every "adapt" cell must not change any prediction."""
    poisoned = FakeCells(cells.counts.copy().tolil(), cells.library, cells.condition, cells.genes)
    for (c, part), rows in pools.items():
        if part == "adapt":
            poisoned.counts[rows] = 1e6
    poisoned.counts = poisoned.counts.tocsr()
    a = predict_pairs(None, cells, pools, ["A+B"], "g", PANEL, draws=1, log=lambda m: None, **FAKES)
    b = predict_pairs(None, poisoned, pools, ["A+B"], "g", PANEL, draws=1, log=lambda m: None, **FAKES)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_singles_transform_control_cells(cells, pools):
    out = predict_singles(None, cells, pools, ["A", "C"], "g", PANEL, draws=1, log=lambda m: None, **FAKES)
    q = _mean(cells, pools[(CONTROL, "infer")])[:4]
    kA = float(cells.counts[pools[("A", "infer")]].mean())
    kC = float(cells.counts[pools[(CONTROL, "infer")]].mean())
    np.testing.assert_allclose(out["query"].loc["A"], q)
    np.testing.assert_allclose(out["diff"].loc["A"], q + q * kA - q * kC)


def test_effect_embeddings_subtract_control(cells, pools):
    pytest.importorskip("torch")  # torch only exists on GPU2; setup.sh runs this test there

    def embed(model, x):  # identity "embedding": each cell's counts
        return x

    e = effect_embeddings(None, cells, pools, ["A", "B"], window=4, embed=embed)
    expected = _mean(cells, pools[("A", "infer")]) - _mean(cells, pools[(CONTROL, "infer")])
    np.testing.assert_allclose(e.loc["A"], expected)
    assert list(e.index) == ["A", "B"] and e.shape[1] == len(GENES)


def test_save_load_roundtrip(cells, pools, tmp_path):
    pairs = predict_pairs(None, cells, pools, ["A+B"], "g", PANEL, draws=1, log=lambda m: None, **FAKES)
    emb = pd.DataFrame(np.ones((2, 3)), index=["A", "B"])
    save_run(tmp_path / "run.npz", pairs=pairs, embeddings=emb, meta={"draws": 1})
    back = load_run(tmp_path / "run.npz")
    for k in pairs:
        pd.testing.assert_frame_equal(back["pairs"][k], pairs[k])
    np.testing.assert_allclose(back["embeddings"], emb)
    assert back["meta"] == {"draws": 1} and back["singles"] == {}
