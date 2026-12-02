"""Predictions for one stage's genes, on synthetic cells and a tiny STACK."""

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from stack_cellline.artifact import load_finetuned
from stack_cellline.predict import PredictConfig, load_predictions, predict_stage, query_rows, save_predictions
from stack_cellline.tasks import StageCells

from conftest import CONTROL, SOURCE, TARGET, TINY_CONFIG

GENES = ["G5", "G6", "G7"]
VOCAB = [f"V{i}" for i in range(TINY_CONFIG["n_genes"])]
CONFIG = PredictConfig(n_query=6, draws=2, seed=0)


def stage_cells(with_truth: bool = True) -> StageCells:
    """Ten source-line and ten target-line cells per gene, 12 target-line and 8 source-line
    controls, all on the 40-gene vocabulary."""
    rng = np.random.default_rng(0)
    line, target = [], []
    for gene in GENES:
        line += [SOURCE] * 10 + [TARGET] * 10
        target += [gene] * 20
    line += [TARGET] * 12 + [SOURCE] * 8
    target += [CONTROL] * 20
    line, target = np.array(line), np.array(target)
    counts = sparse.csr_matrix(rng.poisson(3.0, size=(len(line), len(VOCAB))).astype(np.float32))
    rows = np.arange(len(line))
    pick = lambda which, gene: rows[(line == which) & (target == gene)]  # noqa: E731
    return StageCells(
        stage="val", source_line=SOURCE, target_line=TARGET, control_label=CONTROL, counts=counts,
        library=np.asarray(counts.sum(axis=1)).ravel() + 50.0, genes=list(VOCAB), line=line, target=target,
        inputs={g: pick(SOURCE, g) for g in GENES},
        query_controls=pick(TARGET, CONTROL), source_controls=pick(SOURCE, CONTROL),
        truth={g: pick(TARGET, g) for g in GENES} if with_truth else None,
    )


@pytest.fixture
def genelist(tmp_path):
    path = tmp_path / "vocab.pkl"
    path.write_bytes(pickle.dumps(VOCAB))
    return path


@pytest.fixture
def frozen(tiny_checkpoint):
    return load_finetuned(tiny_checkpoint)


def test_profiles_cover_every_gene_and_diff_subtracts_the_control_prompt(frozen, genelist):
    cells = stage_cells()
    panel = VOCAB[:10]
    out = predict_stage(frozen, cells, genelist, PredictConfig(n_query=6, draws=1), panel=panel)

    assert list(out.raw.index) == GENES and list(out.raw.columns) == panel
    assert np.isfinite(out.raw.to_numpy()).all() and (out.raw.to_numpy() >= 0).all()
    # One draw: diff is the query's observed profile plus generated minus generated-from-controls.
    pd.testing.assert_frame_equal(out.diff, out.raw + out.query - out.control, check_exact=False)
    query = cells.counts[out.query_rows].toarray().astype(np.float64)[:, :10]
    observed = np.log1p(query / cells.library[out.query_rows, None] * 1e4)
    np.testing.assert_allclose(out.query.to_numpy(), observed.mean(axis=0))


def test_each_gene_is_predicted_the_same_way_alone_or_with_others(frozen, genelist):
    cells = stage_cells()
    together = predict_stage(frozen, cells, genelist, CONFIG)
    again = predict_stage(frozen, cells, genelist, CONFIG)
    alone = predict_stage(frozen, cells, genelist, CONFIG, genes=["G6"])

    pd.testing.assert_frame_equal(together.raw, again.raw)
    pd.testing.assert_series_equal(together.raw.loc["G6"], alone.raw.loc["G6"])
    pd.testing.assert_series_equal(together.diff.loc["G6"], alone.diff.loc["G6"])


def test_answers_are_never_read(frozen, genelist):
    cells = stage_cells()
    before = predict_stage(frozen, cells, genelist, CONFIG)
    answers = np.concatenate(list(cells.truth.values()))
    counts = cells.counts.tolil()
    counts[answers] = 1000.0
    cells.counts = counts.tocsr()
    after = predict_stage(frozen, cells, genelist, CONFIG)

    pd.testing.assert_frame_equal(before.raw, after.raw)
    pd.testing.assert_frame_equal(before.diff, after.diff)


def test_query_cells_depend_on_the_seed_alone():
    cells = stage_cells(with_truth=False)
    chosen = query_rows(cells, CONFIG)
    cells.query_controls = cells.query_controls[::-1]
    np.testing.assert_array_equal(query_rows(cells, CONFIG), chosen)
    assert len(chosen) == 6 and set(chosen) <= set(cells.query_controls)
    assert not np.array_equal(query_rows(cells, PredictConfig(n_query=6, seed=1)), chosen)


def test_refuses_a_trainable_model(tiny_model, genelist):
    with pytest.raises(ValueError, match="load_finetuned"):
        predict_stage(tiny_model, stage_cells(), genelist, CONFIG)


def test_saved_predictions_load_back(frozen, genelist, tmp_path):
    out = predict_stage(frozen, stage_cells(), genelist, CONFIG, panel=VOCAB[:8])
    save_predictions(tmp_path / "p.npz", out)
    back = load_predictions(tmp_path / "p.npz")

    for name in ("raw", "diff"):
        pd.testing.assert_frame_equal(getattr(back, name), getattr(out, name), rtol=1e-6)
    for name in ("query", "control"):
        pd.testing.assert_series_equal(getattr(back, name), getattr(out, name), rtol=1e-6)
    np.testing.assert_array_equal(back.query_rows, out.query_rows)
    assert back.settings == out.settings
