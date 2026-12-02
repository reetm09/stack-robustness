"""Validation during training: the curve, the best step, and a training run left unchanged."""

import json

import pytest
import torch
from stack_ttt.adapt import AdaptConfig
from stack_ttt.lora import adapter_state

from stack_cellline.artifact import load_finetuned, read_settings
from stack_cellline.finetune import FinetuneConfig, finetune, validation_loss
from stack_cellline.tasks import validation_rows


def config(val_every: int) -> FinetuneConfig:
    return FinetuneConfig(rank=2, alpha=4.0, adapt=AdaptConfig(steps=5, lr=1e-2, n_cells=16, n_kept=4, seed=0),
                          val_windows=1, val_every=val_every)


def test_validating_during_training_leaves_the_run_unchanged(tiny_checkpoint, tiny_data, tmp_path):
    data, split = tiny_data
    plain = finetune(tiny_checkpoint, data, split, tmp_path / "plain", config(0))
    checked = finetune(tiny_checkpoint, data, split, tmp_path / "checked", config(2))

    assert [h["loss"] for h in checked.history] == [h["loss"] for h in plain.history]
    for (a1, b1), (a2, b2) in zip(adapter_state(plain.model), adapter_state(checked.model)):
        assert torch.equal(a1, a2) and torch.equal(b1, b2)
    assert checked.val_before["loss"] == pytest.approx(plain.val_before["loss"])
    assert checked.val_after["loss"] == pytest.approx(plain.val_after["loss"])
    assert plain.best_step is None and not (tmp_path / "plain" / "adapter_best.pt").exists()


def test_curve_lists_every_check_and_the_best_step_is_saved(tiny_checkpoint, tiny_data, tmp_path):
    data, split = tiny_data
    out = tmp_path / "run"
    run = finetune(tiny_checkpoint, data, split, out, config(2))

    curve = [json.loads(line) for line in (out / "val_curve.jsonl").read_text().splitlines()]
    assert [c["step"] for c in curve] == [0, 2, 4, 5]  # before training, every 2 steps, after the last
    losses = [c["loss"] for c in curve]
    assert run.best_step == curve[losses.index(min(losses))]["step"]
    assert run.val_best["loss"] == min(losses)
    assert json.loads((out / "val.json").read_text())["best"]["step"] == run.best_step
    assert json.loads((out / "run.json").read_text())["best_step"] == run.best_step
    assert read_settings(out / "adapter_best.pt")["step"] == run.best_step
    assert read_settings(out / "adapter.pt")["step"] == 5

    rows = validation_rows(data, split)
    best = load_finetuned(tiny_checkpoint, out / "adapter_best.pt")
    assert validation_loss(best, data.counts, rows, config(2))["loss"] == pytest.approx(run.val_best["loss"])
    zero_shot = load_finetuned(tiny_checkpoint)
    assert validation_loss(zero_shot, data.counts, rows, config(2))["loss"] == pytest.approx(curve[0]["loss"])
