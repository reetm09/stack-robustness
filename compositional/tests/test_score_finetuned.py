"""score_finetuned: model names, order handling and the scores.csv merge (no files, no model)."""

import importlib.util
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location("score_finetuned", Path(__file__).parents[1] / "scripts/score_finetuned.py")
score_finetuned = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score_finetuned)

GENES = ["g0", "g1"]


def test_names_and_orders():
    idx = ["A+B", "B+A"]
    diff = pd.DataFrame([[1.0, 1.0], [3.0, 3.0]], index=idx, columns=GENES)
    m = score_finetuned.finetuned_models({"diff": diff, "raw": diff * 10}, ["A+B"], GENES)
    assert list(m) == list(score_finetuned.MODELS)
    assert m["stack_finetuned"].loc["A+B", "g0"] == 1.0
    assert m["stack_finetuned_ba"].loc["A+B", "g0"] == 3.0
    assert m["stack_finetuned_both"].loc["A+B", "g0"] == 2.0
    assert m["stack_finetuned_raw"].loc["A+B", "g0"] == 10.0


def test_merge_keeps_frozen_and_baselines():
    cols = ["panel", "model", "perturbation", "metric", "value", "gap_closed", "truth"]
    old = pd.DataFrame([["hvg2000", "additive", "A+B", "wmse", 0.1, 0.0, "halves"],
                        ["hvg2000", "stack_frozen", "A+B", "wmse", 0.2, 0.0, "halves"],
                        ["hvg2000", "stack_finetuned", "A+B", "wmse", 9.9, 0.0, "halves"]], columns=cols)
    new = pd.DataFrame([["hvg2000", "stack_finetuned", "A+B", "wmse", 0.5, 0.0, "halves"]], columns=cols)
    once = score_finetuned.merge(old, new)
    pd.testing.assert_frame_equal(once, score_finetuned.merge(once, new))
    assert sorted(once["model"]) == ["additive", "stack_finetuned", "stack_frozen"]
    assert once.loc[once.model == "stack_finetuned", "value"].item() == 0.5
