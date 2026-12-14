"""select_finetune: the selection rule on synthetic sweep folders (no model, no GPU)."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("select_finetune", Path(__file__).parents[1] / "scripts/select_finetune.py")
sel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sel)

RECIPE = {"rank": 8, "alpha": 16.0, "steps": 2000, "val_every": 500, "lr": 3e-4, "weight_decay": 0.01,
          "schedule": "cosine", "warmup": 0.1, "reveal": "prompt", "train_cls": False, "n_cells": 512,
          "n_kept": 128, "seed": 0}


def write_run(sweep, seed, scope, curve, finished=True, recipe=None):
    """curve: {step: (diff, raw)}."""
    d = sweep / f"s_gene_seed{seed}_val_{scope}"
    d.mkdir(parents=True)
    lines = []
    for step, (diff, raw) in curve.items():
        lines.append(json.dumps({"step": step, "wmse_diff": diff, "wmse_diff_ab": diff, "wmse_diff_ba": diff,
                                 "wmse_raw": raw, "wmse_raw_ab": raw, "wmse_raw_ba": raw,
                                 "wmse_query": 0.05, "wmse_additive": 0.01}))
    (d / "val_curve.jsonl").write_text("\n".join(lines) + "\n")
    if finished:
        (d / "run.json").write_text(json.dumps({"config": {**(recipe or RECIPE), "scope": scope},
                                                "split": f"s_gene_seed{seed}_val", "n_held": 30, "n_train_pairs": 50}))


def run(sweep):
    long, runs = sel.read_sweep(sweep)
    cands, warnings = sel.candidates(long)
    return long, runs, cands, warnings, sel.choose(cands, long)


def test_lowest_mean_over_seeds_wins(tmp_path):
    for seed in (0, 1):
        write_run(tmp_path, seed, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1), 1000: (0.045, 0.09)})
        write_run(tmp_path, seed, "all_cross_cell", {0: (0.06, 0.5), 500: (0.04, 0.1), 1000: (0.041, 0.09)})
    *_, chosen = run(tmp_path)
    assert (chosen["scope"], chosen["step"], chosen["output"]) == ("all_cross_cell", 500, "diff")
    assert chosen["mean_val_wmse"] == pytest.approx(0.04)
    assert not chosen["at_grid_edge"]


def test_step0_is_never_chosen(tmp_path):
    for seed in (0, 1):
        write_run(tmp_path, seed, "final_block", {0: (0.01, 0.5), 500: (0.05, 0.1)})
    *_, chosen = run(tmp_path)
    assert chosen["step"] == 500


def test_ties_go_to_fewer_steps_then_final_block_then_diff(tmp_path):
    for seed in (0, 1):
        write_run(tmp_path, seed, "final_block", {0: (0.06, 0.5), 500: (0.04, 0.04), 1000: (0.04, 0.04)})
        write_run(tmp_path, seed, "all_cross_cell", {0: (0.06, 0.5), 500: (0.04, 0.04), 1000: (0.04, 0.04)})
    *_, cands, _, chosen = run(tmp_path)
    assert (chosen["scope"], chosen["step"], chosen["output"]) == ("final_block", 500, "diff")
    top = cands[cands.eligible].iloc[:4][["scope", "step", "output"]].values.tolist()
    assert top == [["final_block", 500, "diff"], ["final_block", 500, "raw"],
                   ["all_cross_cell", 500, "diff"], ["all_cross_cell", 500, "raw"]]


def test_grid_edge_is_flagged(tmp_path):
    for seed in (0, 1):
        write_run(tmp_path, seed, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1), 1000: (0.04, 0.09)})
    *_, chosen = run(tmp_path)
    assert chosen["step"] == 1000 and chosen["at_grid_edge"]


def test_candidate_missing_a_seed_is_not_eligible(tmp_path):
    write_run(tmp_path, 0, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1), 1000: (0.01, 0.09)})
    write_run(tmp_path, 1, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1)})  # stopped before 1000
    *_, warnings, chosen = run(tmp_path)
    assert chosen["step"] == 500
    assert any("1/2 seeds" in w for w in warnings)


def test_unfinished_runs_are_ignored(tmp_path):
    write_run(tmp_path, 0, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1)})
    write_run(tmp_path, 0, "all_cross_cell", {0: (0.06, 0.5), 500: (0.001, 0.1)}, finished=False)
    long, runs, *_ = run(tmp_path)
    assert set(long.scope) == {"final_block"} and len(runs) == 1


def test_checks_catch_recipe_and_step0_mismatch(tmp_path):
    write_run(tmp_path, 0, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1)})
    write_run(tmp_path, 0, "all_cross_cell", {0: (0.07, 0.5), 500: (0.05, 0.1)}, recipe={**RECIPE, "lr": 1e-3})
    long, runs = sel.read_sweep(tmp_path)
    problems = sel.check_runs(long, runs)
    assert any("recipe" in p for p in problems) and any("step 0" in p for p in problems)


def test_main_writes_the_record(tmp_path, monkeypatch):
    sweep, out = tmp_path / "sweep", tmp_path / "out"
    for seed in (0, 1):
        write_run(sweep, seed, "final_block", {0: (0.06, 0.5), 500: (0.05, 0.1), 1000: (0.045, 0.09)})
        write_run(sweep, seed, "all_cross_cell", {0: (0.06, 0.5), 500: (0.04, 0.1), 1000: (0.041, 0.09)})
    monkeypatch.setattr("sys.argv", ["select_finetune.py", "--sweep", str(sweep), "--out", str(out)])
    sel.main()
    rec = json.loads((out / "selection.json").read_text())
    assert rec["chosen"]["scope"] == "all_cross_cell" and rec["status"].startswith("proposal")
    assert rec["references"]["mean"]["additive"] == pytest.approx(0.01)
    assert {"candidates.csv", "per_seed.csv", "selection.json", "SELECTION.md"} <= {p.name for p in out.iterdir()}
