# Step 8 plan: fine-tuned STACK on S-gene (`s_gene.sh` and what it runs)

## Context
Frozen STACK on S-all is running (step 7). Step 8 asks whether fine-tuning helps STACK predict
held-out **combinations** (Q4), and whether making both prompt orders agree helps (Q5).

**How this differs from Soo (Study 1).** Soo fine-tuned STACK to a **new cell line**: same task
format STACK was trained on (prompt = perturbed cells, query = control cells → target = perturbed
cells), new data distribution. For us the cell line (K562, Norman) is not new; the **task** is.
STACK's in-context training always had a *control* query. We give it a query that is *already
perturbed* (gene B's cells) and ask for A+B. So we fine-tune to teach the **composition task
format**, not a new domain. We reuse Soo's training machinery and recipe (which is `stack_ttt`
unchanged: LoRA + STACK's own loss + AdamW/cosine), but the windows are built from pairs.

## What we fine-tune on (per S-gene seed k)
- **Training examples:** every *training* double A+B of the seed, in **both orders**:
  - window 1: prompt = A's cells, query = B's cells, target = A+B's cells
  - window 2: prompt = B's cells, query = A's cells, target = A+B's cells (same target)
  - `stack_ttt.tasks.shared_tasks(train_doubles)` builds exactly this list (~85 pairs → ~170 tasks).
- **Which cells:** single-gene cells from the **"adapt" half** only (`single_pools(seed=0)`, the same
  split the frozen run uses); the **"infer" half** is kept for prediction, so fine-tuning never
  trains on the cells it later predicts from. Target cells = all cells of that training double.
- **Never loaded:** cells of validation or test doubles (assert, like the frozen runner's guard).
- **Sweep vs final:** sweep trains on `s_gene_seed{k}_val_conditions.csv` train rows and validates on
  its val pairs; the final run trains on `s_gene_seed{k}_conditions.csv` train rows and predicts test once.

## Training recipe (Soo's, D2)
- LoRA rank 8 / alpha 16 via `stack_ttt.lora.inject_lora` + `stack_targets(scope)`; base frozen.
- Loss `stack_ttt.objective.ttt_loss` (energy distance incl. frozen-teacher embeddings, NB
  reconstruction, sliced Wasserstein); f_CLS frozen; `reveal="prompt"`; 512-cell windows, 128 prompt.
- `stack_ttt.adapt.adapt`: AdamW lr 3e-4, wd 0.01, cosine, 10% warm-up, **2,000 steps** (small grid).
- **Validation by prediction, not loss (D3):** `adapt`'s `monitor` hook every 500 steps (0, 500, …,
  2000) generates the val pairs in both orders with the infer cells (reuse
  `stack_compositional.stack_run.predict_pairs`) and scores median wMSE (HVG, halves) via the seed's
  `_val_halves.npz` context, raw and diff. Adapter state saved at each check.
  Sanity check built in: step 0 (adapters = 0) must equal frozen STACK.

## Grid (small, confirmed)
- Phase A (Q4): scope ∈ {final_block, all_cross_cell} × 5 seeds, λ = 0 → 10 runs.
- Phase B (Q5): order-consistency at the winning scope, one λ → 5 runs. **The term is defined
  separately before Phase B** (needs its own loop; `adapt` has no extra-loss hook).
- Selection: median val wMSE averaged over seeds; ties → fewer steps / final_block / λ = 0.
  Written to `PROTOCOL.md`, frozen, then test run once.
- Cost: 0.32 s/step (Soo) → ~11 min training + ~4 min per val check ≈ 30 min/run; Phase A ≈ 5 h on
  one GPU, ~1.7 h on GPUs 4/5/7.

## Files
- `compositional/src/stack_compositional/finetune.py` (new): `training_tasks(split)`, cell loading
  guard, `finetune(...)` wrapping `inject_lora` + `adapt` with the wMSE monitor; saves
  `adapter_step{n}.pt` (`stack_ttt.lora.adapter_state`), `val_curve.jsonl`, `history.jsonl`, `run.json`.
- `compositional/scripts/finetune_run.py` (new): `--split s_gene_seed{k}_val|s_gene_seed{k}`,
  `--scope`, `--steps`, `--val-every`, `--adapter` (final: load chosen step, predict test,
  save like `frozen.npz` as `finetuned.npz` + scores.csv).
- `compositional/scripts/select_finetune.py` (new): reads all `val_curve.jsonl`, prints the table for PROTOCOL.md.
- `compositional/cluster/s_gene.sh` (new): `s_gene.sh sweep <gpu> "<seeds>" [--dry-run]` loops scope × seeds;
  `s_gene.sh test <gpu>` runs the frozen settings. Same style as `s_all.sh` (common.sh, tee logs, time -v).
- `compositional/tests/test_finetune.py` (new, fake model): tasks = training doubles in both orders only;
  no val/test cells loaded; only adapt-half cells in training windows; step-0 prediction = frozen; save/load.
- `cluster/README.md`, `PLAN.md` step 8, `PROTOCOL.md` grid: update.

## Watching training: Weights & Biases (yes, optional flag)
- `wandb` 0.31.2 is already in `stack-comp` (Soo's env); not logged in on GPU2 yet (`wandb login` once).
- `finetune_run.py --wandb` (off by default): one run per (seed, scope), grouped by sweep, logging
  every step: loss + its components and lr; every val check: val wMSE (raw, diff) and step.
  Config = all settings. Project name e.g. `stack-exp2`.
- The local files (`history.jsonl`, `val_curve.jsonl`) stay the source of truth for selection;
  wandb is only for watching. `WANDB_MODE=offline` works if you'd rather not upload.

## To-do list (one item at a time, approval after each; updated 2026-12-07)
1. ~~Save the step 8 plan in the repo~~ (done)
2. ~~`finetune.py`~~ (done)
3. ~~Fake-model tests~~ (done, 14 pass)
4. ~~`scripts/finetune_run.py`~~ (done; progress logging and `--wandb-entity` added)
5. ~~`cluster/s_gene.sh` and README~~ (done; logs line-buffered)
6. ~~wandb login and dry run~~ (done)
7. ~~GPU mini run~~ (done: works; 0.22 s/step; about 30 min per sweep run)
8. **Reet, running now:** Phase A sweep, 10 runs, on GPUs 4/5/6 (`s_gene.sh sweep <gpu> "<seeds>"`).
8b. **Me, on the CPU, now: put frozen STACK into the tables.**
   1. New `compositional/scripts/score_stack.py` (same merge pattern as `scripts/score_cpu.py::run_split`:
      replace only its own model rows in `results/compositional/<split>/scores.csv`; re-running gives the
      same file). From `results/compositional/stack/<split>/frozen.npz` (`stack_run.load_run`):
      - `stack_frozen` = diff, listed order (the main output, fixed in advance by D3);
      - `stack_frozen_ba` = diff, reversed order, renamed back to the listed pair;
      - `stack_both` = `combine.symmetric(diff_ab, diff_ba)`;
      - `stack_frozen_raw` = raw, listed order (D3: reported alongside).

      Scored with `ctx.score` and `combine.residual_pearson_scores` against both the halves and the
      all-cells contexts. Splits: s_all and s_shared.
   2. `scripts/make_table.py`: add a "STACK frozen, raw output" row to the S-all and S-shared tables only.
   3. `tests/test_score_stack.py`: the reversed order lands on the right pair; `stack_both` is the mean
      of the two orders; the merge is idempotent. The full suite stays green.
   4. Run `score_stack.py`, then `make_table.py` → `EVALUATION.md` and `tables/*.tex`.
   5. If make_table warns that HEADLINE.md is stale: propose new HEADLINE wording as a separate step
      for approval.
9. Write `select_finetune.py` (reads every sweep `val_curve.jsonl`). Pick scope, step and raw vs diff
   by median validation wMSE averaged over seeds; per-seed results shown. Fill in `PROTOCOL.md` (Reet approves).
10. Define the Q5 order-consistency term with Reet, implement it, run Phase B (5 runs), and add λ to PROTOCOL.md.
11. Freeze PROTOCOL.md. Reet runs `s_gene.sh final` once per seed. Score, then `make_table.py`.
12. `stack_embed_ridge` on S-gene, using the S-all embeddings (CPU).
13. Supplemental: forgetting check (fine-tuned vs frozen STACK on single-gene predictions).
14. Later CPU items: `weighted` built from STACK's own single-gene predictions (S-all, step 7);
    commit the conda-path fixes and new results (ask first).

## Reading the wandb charts
- **train/mmd_loss** ("energy"): the energy distance between generated and true A+B cells. It is
  the part that teaches the task, so **this is the curve to watch**; it should trend down. It is
  noisy because each step is a different pair, so set smoothing to about 0.9.
- **train/recon_loss**: masked-gene reconstruction. Flat around 0.4–0.5 is normal; a sharp rise
  means the model is being damaged.
- **train/sw_loss**: a small regularizer, about 0.06; it should stay flat.
- **train/cls_loss**: the frozen classifier term (about 1.0); it cannot train, so ignore it.
  **train/loss** (the total) includes it, so read mmd_loss rather than the total.
- **train/lr**: warm-up for the first 10% of steps, then cosine decay to 0.
- **val/wmse_diff**: **the number that picks the settings**. It is the median validation wMSE,
  averaged over the two orders; lower is better. Each run has 5 points: steps 0, 500, 1000, 1500
  and 2000. Step 0 is frozen STACK.
  - val/wmse_diff_ab and val/wmse_diff_ba: each order on its own (watch whether the gap closes);
  - val/wmse_raw: generated cells as they come out; it falls fast as the shift is learned;
  - val/wmse_query: the "do nothing" floor (constant); fine-tuning is only useful below it;
  - val/wmse_additive: the additive baseline (constant), the bar to beat.
- **A good run:** mmd_loss trending down, recon flat, val/wmse_diff falling from step 0 toward or
  below additive.
- **Overfitting:** the training loss keeps falling while validation wMSE turns back up. The best
  step is then earlier than 2000, and selection (item 9) picks it.

## Decided 2026-12-07
- **No anchor tasks** in training: pure pair tasks (`shared_tasks`), no single-gene/control-query tasks.
- **Supplemental, later: forgetting check.** After fine-tuning, score the fine-tuned model on STACK's
  *native* single-gene task (prompt X, query control → X; `stack_run.predict_singles`) and compare with
  frozen STACK's singles from the S-all run. Worse singles = the new task made it forget the old one.
  (Anchor tasks would be the fix to try if it does.)

## Verification
1. `pytest -q` in `compositional/` (CPU, fake model).
2. `s_gene.sh sweep 7 "0" --dry-run` prints the right commands.
3. GPU mini run: seed 0, `--steps 20 --val-every 10`, 3 val pairs; check step-0 wMSE equals frozen,
   loss falls, files written.
4. Then Phase A in tmux on free GPUs (after the s_all run finishes or on a different GPU).
