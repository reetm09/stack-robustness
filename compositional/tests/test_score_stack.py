"""score_stack: order handling and the scores.csv merge (no files, no model)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("score_stack", Path(__file__).parents[1] / "scripts/score_stack.py")
score_stack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score_stack)

GENES = ["g0", "g1"]


def pairs():
    idx = ["A+B", "B+A", "C+D", "D+C"]
    diff = pd.DataFrame([[1.0, 1.0, 0.0], [3.0, 3.0, 0.0], [5.0, 5.0, 0.0], [7.0, 7.0, 0.0]], index=idx, columns=GENES + ["g2"])
    raw = diff * 10
    return {"diff": diff, "raw": raw}


def test_orders_land_on_the_listed_pair():
    m = score_stack.stack_models(pairs(), ["A+B", "C+D"], GENES)
    assert list(m) == list(score_stack.MODELS)
    for k in m:
        assert list(m[k].index) == ["A+B", "C+D"] and list(m[k].columns) == GENES
    assert m["stack_frozen"].loc["A+B", "g0"] == 1.0 and m["stack_frozen_ba"].loc["A+B", "g0"] == 3.0
    assert m["stack_frozen_ba"].loc["C+D", "g0"] == 7.0
    np.testing.assert_allclose(m["stack_both"].to_numpy(), [[2.0, 2.0], [6.0, 6.0]])
    assert m["stack_frozen_raw"].loc["C+D", "g1"] == 50.0


def test_missing_order_is_an_error():
    p = pairs()
    p["diff"] = p["diff"].drop(index="D+C")
    with pytest.raises(ValueError, match="both orders"):
        score_stack.stack_models(p, ["A+B", "C+D"], GENES)


def test_merge_replaces_only_its_rows_and_is_idempotent():
    cols = ["panel", "model", "perturbation", "metric", "value", "gap_closed", "truth"]
    old = pd.DataFrame([["hvg2000", "additive", "A+B", "wmse", 0.1, 0.0, "halves"],
                        ["hvg2000", "stack_frozen", "A+B", "wmse", 9.9, 0.0, "halves"]], columns=cols)
    new = pd.DataFrame([["hvg2000", "stack_frozen", "A+B", "wmse", 0.5, 0.0, "halves"],
                        ["hvg2000", "stack_both", "A+B", "wmse", 0.4, 0.0, "halves"]], columns=cols)
    once = score_stack.merge(old, new)
    twice = score_stack.merge(once, new)
    pd.testing.assert_frame_equal(once.reset_index(drop=True), twice.reset_index(drop=True))
    assert sorted(once["model"]) == ["additive", "stack_both", "stack_frozen"]
    assert once.loc[once.model == "stack_frozen", "value"].item() == 0.5
