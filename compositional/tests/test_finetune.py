"""finetune with a fake STACK: no checkpoint, no GPU. Needs torch (skipped on the laptop, runs on GPU2).

The fake model has STACK's module names (layers.i.gene_attn.qkv/proj, output_mlp.0/3, cls), so the
real LoRA injection is used. STACK's loss is replaced by a small function of the adapted layers
(`fake_window_loss`), patched into stack_ttt.adapt, which both `adapt` and our `train` call.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import stack_ttt.adapt as ttt_adapt  # noqa: E402
from stack_ttt.lora import lora_modules  # noqa: E402
from stack_ttt.tasks import task_rows  # noqa: E402

from stack_compositional import finetune as ft  # noqa: E402

DIM = 3


class FakeStack(nn.Module):
    def __init__(self, n_layers=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            block = nn.Module()
            block.gene_attn = nn.Module()
            block.gene_attn.qkv = nn.Linear(DIM, DIM)
            block.gene_attn.proj = nn.Linear(DIM, DIM)
            self.layers.append(block)
        self.output_mlp = nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Identity(), nn.Linear(DIM, DIM))
        self.cls = nn.Linear(DIM, 1)

    def forward(self, x):
        for block in self.layers:
            x = block.gene_attn.proj(block.gene_attn.qkv(x))
        return self.output_mlp(x)


def fake_window_loss(model, cells, task, pools, config, rng, device):
    x = torch.from_numpy(rng.normal(size=(4, DIM)).astype(np.float32))
    loss = (model(x) - 1.0).pow(2).mean()
    return {"loss": loss, "recon_loss": loss.detach(), "mmd_loss": loss.detach() * 0,
            "sw_loss": loss.detach() * 0, "cls_loss": loss.detach() * 0, "mean_loss": loss.detach() * 0}


@pytest.fixture(autouse=True)
def patched_loss(monkeypatch):
    monkeypatch.setattr(ttt_adapt, "_window_loss", fake_window_loss)


SPLIT_CSV = """condition,kind,split,category
control,control,train,
A,single,train,
B,single,train,
C,single,train,
D,single,train,
A+B,combination,train,
B+C,combination,train,
A+C,combination,val,unseen 1/2
C+D,combination,val,unseen 2/2
"""


@pytest.fixture
def split(tmp_path):
    path = tmp_path / "s_gene_seedX_val_conditions.csv"
    path.write_text(SPLIT_CSV)
    return ft.read_split(path)


@dataclass
class FakeCells:
    counts: sparse.csr_matrix
    library: np.ndarray
    condition: np.ndarray
    genes: list


def fake_cells(conditions, n=10, seed=0):
    rng = np.random.default_rng(seed)
    cond = np.repeat(conditions, n)
    X = rng.poisson(2.0, size=(len(cond), 6)).astype(float) + 1
    return FakeCells(sparse.csr_matrix(X), X.sum(axis=1), cond, [f"g{i}" for i in range(6)])


def config(**kw):
    base = dict(scope="final_block", rank=2, alpha=4.0, steps=12, val_every=4, warmup=0.25)
    return ft.FinetuneConfig(**(base | kw))


def adapted(cfg, seed=0):
    model = FakeStack(seed=seed)
    ft.add_adapters(model, cfg)
    return model


def adapter_tensors(model):
    return [t.detach().clone() for m in lora_modules(model) for t in (m.lora_A, m.lora_B)]


TASKS = ft.training_tasks(["A+B", "B+C"])


# --- split, cells, tasks -------------------------------------------------------------------------


def test_read_split(split):
    assert split["train"] == ["A+B", "B+C"]
    assert split["held"] == ["A+C", "C+D"] and split["held_as"] == "val"
    assert split["singles"] == ["A", "B", "C", "D"]
    assert ft.conditions_to_load(split) == {"A", "B", "C", "D", "control", "A+B", "B+C"}


def test_tasks_are_training_pairs_in_both_orders():
    got = {(t.prompt, t.query, t.target) for t in TASKS}
    assert got == {("A", "B", "A+B"), ("B", "A", "A+B"), ("B", "C", "B+C"), ("C", "B", "B+C")}
    assert len(TASKS) == 4


def test_check_loaded_refuses_held_out_and_unknown_doubles(split):
    ok = ["control", "A", "B", "C", "D", "A+B", "B+C"]
    ft.check_loaded(np.array(ok), split)
    with pytest.raises(ValueError, match="held-out"):
        ft.check_loaded(np.array(ok + ["A+C"]), split)
    with pytest.raises(ValueError, match="outside the training set"):
        ft.check_loaded(np.array(ok + ["A+D"]), split)
    with pytest.raises(ValueError, match="no cells"):
        ft.check_loaded(np.array(["control", "A", "B", "A+B"]), split)


def test_training_windows_use_adapt_cells_only(split):
    cells = fake_cells(sorted(ft.conditions_to_load(split)))
    pools = ft.make_pools(cells.condition, split["singles"])
    for g in split["singles"] + ["control"]:
        adapt_, infer = set(pools[(g, "adapt")]), set(pools[(g, "infer")])
        assert adapt_ and infer and not adapt_ & infer
        assert adapt_ | infer == set(np.flatnonzero(cells.condition == g))
    for task in TASKS:
        prompt, query, target = task_rows(task, pools, cells.condition)
        assert set(prompt) <= set(pools[(task.prompt, "adapt")])
        assert set(query) <= set(pools[(task.query, "adapt")])
        assert set(target) == set(np.flatnonzero(cells.condition == task.target))


# --- training ------------------------------------------------------------------------------------


def test_add_adapters_final_block_targets():
    cfg = config()
    model = FakeStack()
    targets = ft.add_adapters(model, cfg)
    assert targets == ["layers.1.gene_attn.qkv", "layers.1.gene_attn.proj", "output_mlp.0", "output_mlp.3"]
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)


def test_train_matches_stack_ttt_adapt_step_for_step():
    cfg = config()
    a_model, b_model = adapted(cfg), adapted(cfg)
    ref = ttt_adapt.adapt(a_model, None, TASKS, {}, cfg.adapt_config())
    ours = ft.train(b_model, None, TASKS, {}, cfg)
    assert len(ours["history"]) == cfg.steps
    for r, o in zip(ref["history"], ours["history"]):
        assert r["task"].prompt == o["prompt"] and r["task"].query == o["query"]
        assert r["lr"] == pytest.approx(o["lr"]) and r["loss"] == pytest.approx(o["loss"])
    for x, y in zip(adapter_tensors(a_model), adapter_tensors(b_model)):
        torch.testing.assert_close(x, y)


def test_checks_do_not_change_training_and_run_at_the_right_steps():
    cfg = config()
    plain = ft.train(adapted(cfg), None, TASKS, {}, cfg)

    def noisy_check(model, step):  # consumes torch randomness; must not leak into training
        torch.rand(100)
        return {"seen": step}

    checked = ft.train(adapted(cfg), None, TASKS, {}, cfg, on_check=noisy_check)
    assert [h["loss"] for h in plain["history"]] == [h["loss"] for h in checked["history"]]
    assert [c["step"] for c in checked["checks"]] == [0, 4, 8, 12]


def test_step_zero_is_the_frozen_model_and_training_moves_it():
    cfg = config()
    frozen = FakeStack()
    model = adapted(cfg)
    x = torch.randn(5, DIM)
    outputs = {}

    def check(m, step):
        with torch.no_grad():
            outputs[step] = m(x).clone()
        return {}

    ft.train(model, None, TASKS, {}, cfg, on_check=check)
    with torch.no_grad():
        torch.testing.assert_close(outputs[0], frozen(x))
    assert not torch.allclose(outputs[cfg.steps], outputs[0])


def test_on_step_sees_every_step():
    seen = []
    ft.train(adapted(config()), None, TASKS, {}, config(), on_step=seen.append)
    assert [r["step"] for r in seen] == list(range(12))
    assert set(seen[0]) >= {"step", "prompt", "query", "lr", "loss", "mmd_loss"}


def test_save_and_load_adapter(tmp_path):
    cfg = config()
    trained = adapted(cfg)
    ft.train(trained, None, TASKS, {}, cfg)
    ft.save_adapter(tmp_path / "a.pt", trained)
    fresh = adapted(cfg)
    ft.load_adapter(tmp_path / "a.pt", fresh)
    x = torch.randn(5, DIM)
    with torch.no_grad():
        torch.testing.assert_close(fresh(x), trained(x))


# --- validation ----------------------------------------------------------------------------------


class FakeContext:
    """Stands in for EvalContext.score: wMSE = plain MSE per pair, plus an `additive` baseline."""

    def __init__(self, truth):
        self.truth = truth

    def score(self, predictions, perturbations=None):
        perts = list(perturbations)
        models = {"additive": self.truth.loc[perts] + 1.0, **predictions}
        rows = []
        for name, pred in models.items():
            err = ((pred.loc[perts] - self.truth.loc[perts]) ** 2).mean(axis=1)
            rows += [dict(panel="hvg2000", model=name, perturbation=p, metric="wmse", value=v) for p, v in err.items()]
        return pd.DataFrame(rows)


def test_score_orders_maps_the_reversed_order_back():
    held = ["A+C", "C+D"]
    truth = pd.DataFrame([[0.0, 0.0], [0.0, 0.0]], index=held, columns=["g0", "g1"])
    pred = pd.DataFrame([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
                        index=["A+C", "C+A", "C+D", "D+C"], columns=["g0", "g1"])
    scores = ft.score_orders(FakeContext(truth), {"diff": pred}, held)
    v = scores.set_index(["model", "perturbation"])["value"]
    assert v[("stack_finetuned_diff_ab", "A+C")] == 1.0 and v[("stack_finetuned_diff_ba", "A+C")] == 4.0
    assert v[("stack_finetuned_diff_ab", "C+D")] == 9.0 and v[("stack_finetuned_diff_ba", "C+D")] == 16.0
    n = ft.selection_numbers(scores)
    assert n["wmse_diff_ab"] == 5.0 and n["wmse_diff_ba"] == 10.0 and n["wmse_diff"] == 7.5
    assert n["wmse_additive"] == 1.0


def fake_generate(model, prompt, query, genes, genelist_path, num_steps, seed, batch_size):
    return sparse.csr_matrix(query.toarray() + seed)


def fake_profile(counts, library, genes, panel):
    cols = [genes.index(g) for g in panel]
    return pd.Series(np.asarray(sparse.csr_matrix(counts)[:, cols].mean(axis=0)).ravel(), index=list(panel))


def test_finetune_end_to_end_writes_files(split, tmp_path):
    cells = fake_cells(sorted(ft.conditions_to_load(split)))
    pools = ft.make_pools(cells.condition, split["singles"])
    panel = ["g0", "g1", "g2"]
    truth = pd.DataFrame(np.ones((2, 3)), index=split["held"], columns=panel)
    cfg = config()
    validator = ft.Validator(cells, pools, split["held"], FakeContext(truth), "genes.txt", panel, tmp_path,
                             draws=1, log=lambda m: None, generate=fake_generate, mean_log_profile=fake_profile)
    done = []
    model = FakeStack()
    ft.finetune(model, cells, split, pools, cfg, tmp_path, validator=validator,
                on_check_done=lambda step, numbers: done.append(step), log=lambda m: None)
    for name in ("history.jsonl", "val_curve.jsonl", "val_scores.csv", "run.json"):
        assert (tmp_path / name).exists()
    assert done == [0, 4, 8, 12]
    assert sorted(p.name for p in tmp_path.glob("adapter_step*.pt")) == [f"adapter_step{s}.pt" for s in (0, 12, 4, 8)]
    scores = pd.read_csv(tmp_path / "val_scores.csv")
    assert sorted(scores["step"].unique()) == [0, 4, 8, 12]
    curve = pd.read_json(tmp_path / "val_curve.jsonl", lines=True)
    assert {"wmse_raw", "wmse_diff", "wmse_query"} <= set(curve.columns)


def test_finetune_refuses_leaked_cells(split, tmp_path):
    cells = fake_cells(sorted(ft.conditions_to_load(split) | {"A+C"}))
    pools = ft.make_pools(cells.condition, split["singles"])
    with pytest.raises(ValueError, match="held-out"):
        ft.finetune(FakeStack(), cells, split, pools, config(), tmp_path, log=lambda m: None)


def test_stop_at_reproduces_the_prefix_of_the_full_run():
    cfg = config()
    full = ft.train(adapted(cfg), None, TASKS, {}, cfg)
    part = ft.train(adapted(cfg), None, TASKS, {}, cfg, stop_at=5,
                    on_check=lambda m, s: {})
    assert [h["loss"] for h in part["history"]] == [h["loss"] for h in full["history"][:5]]
    assert [h["lr"] for h in part["history"]] == [h["lr"] for h in full["history"][:5]]
    assert [c["step"] for c in part["checks"]] == [0, 4, 5]
    with pytest.raises(ValueError):
        ft.train(adapted(cfg), None, TASKS, {}, cfg, stop_at=13)
