"""Running frozen STACK for Experiment 2: predictions for pairs, single genes, and embeddings (step 6).

In short: three things are produced with the released (frozen) STACK model.
1. **Pair predictions (Q1–Q3).** For a pair A+B, STACK is shown cells with gene A switched on (the
   prompt) and asked to transform cells with gene B switched on (the query) into A+B cells. Each
   pair is done in both orders: A→B and B→A.
2. **Single-gene predictions (for `weighted`).** STACK is shown gene X's cells and asked to
   transform control cells. This gives STACK's own estimate of X's effect, which the `weighted` arm
   combines as w₁·X̂_A + w₂·X̂_B.
3. **Embeddings (for `stack_embed_ridge`, decision D4).** STACK's internal summary (1,600 numbers)
   of gene X's cells, minus that of control cells.

Every prediction comes in two versions:
- **raw**: the profile of the generated cells;
- **diff**: the query's own measured profile + (generated with the real prompt − generated with a
  control prompt), with the same random seed for both. This cancels any shift STACK applies whatever
  the prompt is (STACK tutorial; Studies 1 and 4).

The query's own profile (`query`) is saved too. It is the "preservation" floor STACK must beat.

Technical details:
- Generation is `stack_ttt.predict.generate` (arc-stack's own in-context generation, "mdm" mode, T
  steps) and `stack_ttt.predict.mean_log_profile` (log1p(counts / library · 1e4), library =
  scPerturb's `ncounts`, the scale of our contexts). Import allowed by decision D1; no TTT arm is
  run.
- The loop mirrors `stack_ttt.predict.predict_double` (Study 4) and Stephen's
  `stack_cellline.predict`. Unlike `predict_double`, it keeps **each order separately**, because Q2
  and Q3 need them.
- Draws: `draws` generations per order with seeds 1000·d + 1 (Study 4's). The control-prompt
  generation reuses the same seed, so draws are paired. Profiles are the per-gene median over draws.
- **Cells** (decision 2026-12-06): every single gene's cells and the control cells are split 50/50
  (`stack_ttt.norman.single_pools`, seed 0), and only the **"infer" half** is used as prompts and
  queries. The "adapt" half is kept for fine-tuning (step 8), so frozen and fine-tuned STACK predict
  from the same cells and fine-tuning never trains on them. This matches Study 4 on S-shared.
  Double-perturbation cells are never loaded.
- Embeddings: reimplemented here (Reet's choice) after Andrew's `stack_ttt.retrieval`
  (origin/andrew 229e990). A condition's infer cells are shuffled (seeded) and split into windows of
  ≤ 512 cells holding only that condition. Each window is embedded by the frozen model as fully
  observed prompt cells (`stack_ttt.objective.teacher_embeddings`), and the cell embeddings are
  averaged. e(X) = mean(X) − mean(control).
"""

import zlib

import numpy as np
import pandas as pd

CONTROL = "control"


def draw_seed(draw: int) -> int:
    """Study 4's seed for generation draw `d` (0-based); the control-prompt run reuses it (paired)."""
    return 1000 * draw + 1


def _median(profiles: list) -> pd.Series:
    return pd.concat(profiles, axis=1).median(axis=1)


def predict_transfer(model, cells, prompt_rows, query_rows, reference_rows, genelist_path, panel, num_steps: int,
                     draws: int, batch_size: int, generate=None, mean_log_profile=None) -> dict:
    """One prompt→query transfer: {"raw", "diff", "query"} profiles (Series over `panel`).

    `generate` / `mean_log_profile` default to stack_ttt.predict's; tests pass fakes.
    """
    if generate is None or mean_log_profile is None:
        from stack_ttt.predict import generate as _g, mean_log_profile as _m
        generate, mean_log_profile = generate or _g, mean_log_profile or _m
    q_counts, q_lib = cells.counts[query_rows], cells.library[query_rows]
    observed = mean_log_profile(q_counts, q_lib, cells.genes, panel)
    raw, diff = [], []
    for d in range(draws):
        seed = draw_seed(d)

        def run(rows):
            gen = generate(model, cells.counts[rows], q_counts, cells.genes, genelist_path,
                           num_steps=num_steps, seed=seed, batch_size=batch_size)
            return mean_log_profile(gen, q_lib, cells.genes, panel)

        generated = run(prompt_rows)
        raw.append(generated)
        diff.append(observed + generated - run(reference_rows))
    return {"raw": _median(raw), "diff": _median(diff), "query": observed}


def predict_pairs(model, cells, pools, pair_orders, genelist_path, panel, num_steps=1, draws=2, batch_size=4,
                  log=print, **fakes) -> dict:
    """{"raw"|"diff"|"query": DataFrame pair-orders × panel}. "A+B" = prompt A, query B."""
    reference = pools[(CONTROL, "infer")]
    out = {k: {} for k in ("raw", "diff", "query")}
    for i, p in enumerate(pair_orders):
        a, b = p.split("+")
        res = predict_transfer(model, cells, pools[(a, "infer")], pools[(b, "infer")], reference, genelist_path,
                               panel, num_steps, draws, batch_size, **fakes)
        for k in out:
            out[k][p] = res[k]
        log(f"pair {i + 1}/{len(pair_orders)} {p}")
    return {k: pd.DataFrame(v).T for k, v in out.items()}


def predict_singles(model, cells, pools, singles, genelist_path, panel, num_steps=1, draws=2, batch_size=4,
                    log=print, **fakes) -> dict:
    """STACK's single-gene predictions f(P_X, P_ctrl, Q_ctrl): {"raw"|"diff"|"query": singles × panel}.

    Query = the control infer cells; diff's control prompt is the same control cells, so for a
    single gene, diff = control + generated(X) − generated(control).
    """
    reference = pools[(CONTROL, "infer")]
    out = {k: {} for k in ("raw", "diff", "query")}
    for i, g in enumerate(singles):
        res = predict_transfer(model, cells, pools[(g, "infer")], reference, reference, genelist_path, panel,
                               num_steps, draws, batch_size, **fakes)
        for k in out:
            out[k][g] = res[k]
        log(f"single {i + 1}/{len(singles)} {g}")
    return {k: pd.DataFrame(v).T for k, v in out.items()}


def mean_embeddings(model, counts, rows_by_condition: dict, device="cpu", window: int = 512, seed: int = 0,
                    embed=None) -> dict:
    """Mean frozen-STACK cell embedding per condition (after Andrew's stack_ttt.retrieval.mean_embeddings).

    `embed(model, x)` maps a (1, cells, genes) float tensor to (1, cells, dim) embeddings; default
    `stack_ttt.objective.teacher_embeddings`.
    """
    import torch

    if embed is None:
        from stack_ttt.objective import teacher_embeddings as embed
    means = {}
    for condition, rows in rows_by_condition.items():
        rows = np.random.default_rng([seed, zlib.crc32(condition.encode())]).permutation(np.asarray(rows))
        total = 0.0
        for chunk in np.array_split(rows, int(np.ceil(len(rows) / window))):
            x = torch.from_numpy(counts[chunk].toarray().astype(np.float32))[None].to(device)
            total = total + embed(model, x)[0].double().sum(dim=0).cpu().numpy()
        means[condition] = total / len(rows)
    return means


def effect_embeddings(model, cells, pools, singles, device="cpu", window: int = 512, seed: int = 0,
                      embed=None) -> pd.DataFrame:
    """e(X) = mean embedding of X's infer cells − mean embedding of the control infer cells (D4)."""
    rows = {g: pools[(g, "infer")] for g in singles} | {CONTROL: pools[(CONTROL, "infer")]}
    means = mean_embeddings(model, cells.counts, rows, device=device, window=window, seed=seed, embed=embed)
    return pd.DataFrame({g: means[g] - means[CONTROL] for g in singles}).T


def save_run(path, pairs: dict | None = None, singles: dict | None = None, embeddings: pd.DataFrame | None = None,
             meta: dict | None = None) -> None:
    """One .npz with every table (index and columns stored as strings) plus a JSON `meta` string."""
    import json

    arrays = {"meta": np.array(json.dumps(meta or {}, default=str))}
    for prefix, tables in (("pairs", pairs or {}), ("singles", singles or {})):
        for k, df in tables.items():
            arrays[f"{prefix}_{k}"] = df.to_numpy(dtype=float)
            arrays[f"{prefix}_{k}_index"] = np.array(df.index, dtype=str)
            arrays[f"{prefix}_{k}_columns"] = np.array(df.columns, dtype=str)
    if embeddings is not None:
        arrays["embeddings"] = embeddings.to_numpy(dtype=float)
        arrays["embeddings_index"] = np.array(embeddings.index, dtype=str)
    np.savez_compressed(path, **arrays)


def load_run(path) -> dict:
    """Inverse of `save_run`: {"pairs": {...}, "singles": {...}, "embeddings": DataFrame|None, "meta": dict}."""
    import json

    out = {"pairs": {}, "singles": {}, "embeddings": None}
    with np.load(path, allow_pickle=False) as z:
        out["meta"] = json.loads(str(z["meta"]))
        for key in z.files:
            for prefix in ("pairs", "singles"):
                if key.startswith(prefix + "_") and not key.endswith(("_index", "_columns")):
                    name = key[len(prefix) + 1:]
                    out[prefix][name] = pd.DataFrame(z[key], index=z[key + "_index"].tolist(),
                                                     columns=z[key + "_columns"].tolist())
        if "embeddings" in z.files:
            out["embeddings"] = pd.DataFrame(z["embeddings"], index=z["embeddings_index"].tolist())
    return out
