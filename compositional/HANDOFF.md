# Experiment 2 — handoff (state as of 2026-11-24)

Read this first when picking the work back up. It covers where things stand, how the code is laid
out, why the main choices were made, what comes next, and how to start a session. The details are
in `PLAN.md` (steps, arms, questions), `SPLITS.md` (splits and additivity groups) and `README.md`
(layout).

## In short

We are testing whether STACK can predict what happens when **two** genes are knocked down together
(A+B), given only cells where A alone and B alone were knocked down. The data is Norman 2019
(131 gene pairs, 105 single genes). Done so far:
- data downloaded;
- scoring set up in two ways (half of the cells, and all cells);
- every pair labelled as additive, buffering/synergy or interaction;
- all split files written;
- the simple non-STACK prediction methods written and tested.

Nothing has run on a GPU yet. The next step is `behavior.py`, then running the CPU baselines on
every split, then STACK itself.

---

## 1. Where things stand

- **Branch:** `reet` (in `stack-robustness/`). It was fast-forwarded to `origin/andrew` for the
  shared code.
- **Committed by Reet:** everything up to the split files (latest commit `4efaf82`, "added
  compositional splits and folds").
- **Not committed yet:**
  - modified: `.gitignore`, `EVALUATION.md`, `PLAN.md`, `README.md`, `report.py`, both LaTeX
    tables, `tests/test_report.py`;
  - new: `src/stack_compositional/combine.py`, `tests/test_combine.py`, this file;
  - `data/`: only `data/.gitignore` and `data/README.md` should be committed; the rest is ignored.
- **Tests:** 55 pass (43 + 8 `test_behavior.py` + 4 `test_cpu_baselines.py`, added 2026-12-06) (`cd compositional && python -m pytest -q`).
- **Steps** (from `PLAN.md`):

  | # | step | status |
  |---|---|---|
  | 0–2.7 | setup, plan, table tooling, data, scoring modes, additivity groups, split files | done |
  | 3 | `combine.py`: CPU combination methods + residual Pearson + embedding-ridge head | done (kNN, PCA-linear deferred) |
  | 4 | `behavior.py`: β_prompt, β_query, R², residual Pearson per pair-order (no labels) | done 2026-12-06 |
  | 5.1 | Contexts for S-all + S-gene seeds 0–4 (test + val), both modes | done 2026-12-06 |
  | **5.2–5.6** | **Cache profiles; parallel CPU scoring (weighted, ridge, prompt/query-only); behavior.csv; per-split tables; tests** (PLAN.md "Step 5 detail") | done 2026-12-06 |
  | 6 | `stack_run.py`: STACK generation + "diff" scoring; also compute the single-gene embeddings | GPU |
  | 7 | Q1–Q3 on S-all (frozen STACK, both orders) | GPU |
  | 8 | Q4–Q5 on S-gene (fine-tuned STACK ± order-consistency; embedding-ridge head) | GPU |
  | 9 | Q6 analysis, S-shared reference, final tables, write-up | |

## 2. Hard rules (from Reet)

- **No test-time training.** Never run a TTT arm.
  - *Changed 2026-12-06 (D1):* `stack_ttt`'s **generic parts** may now be imported, the same way
    Study 1 (Soo/Stephen) does: LoRA injection, STACK's loss/objective, windows, `generate`,
    `mean_log_profile` and embeddings.
  - Leave `ttt/` itself untouched; it makes the later merge to main easier.
- **Environment:** locally, always `cs182-finalproject/envs/.venv` (Python 3.12, recreated by Reet).
  On the GPU cluster, Reet's own conda env, built from Soo's (see PLAN.md, D5). It has
  `stack_robustness` and `stack_compositional` installed editable, plus jupyter, nbformat and
  nbconvert.
- **Way of working:**
  - one step at a time, and ask for approval after each;
  - plans are plain numbered steps;
  - check with Reet before generating or using any split.
- **Docs:** two layers, "In short" (plain English) and "Technical details". Explain jargon simply.
- **No invented rules.** Use published definitions (STACK, Norman, Miller et al. / the pasted
  "reference methods").
- **Say where numbers come from:** my own run, or a teammate's committed results.
- **Keep ridge.** Don't add the paper's global-epistasis or linear-regression rows.

## 3. Architecture

```
stack-robustness/                       repo root (branch reet)
  src/stack_robustness/                 SHARED team package (do not fork): EvalContext, 12 metrics,
                                        baselines, DE (scanpy wrapper), wMSE weights
  splits/norman2019_*                   SHARED team split (S-shared) + per-cell halves file
  splits/compositional/                 OURS: additivity_groups.csv, s_all_folds.csv,
                                        s_gene_seed{0..4}[_val]_conditions.csv, s_gene_meta.json
  data/                                 git-ignored except README + .gitignore
    raw/norman/NormanWeissman2019_filtered.h5ad   (699 MB, scPerturb)
    raw/stack_vocab/basecount_1000per_15000max.pkl
    processed/compositional/<split>_{halves,all}.npz   saved EvalContexts
  results/compositional/<split>/scores.csv           long-format scores (+ `truth` column)
  ttt/                                  Study 4 (Andrew) — ignore
  compositional/                        OUR study
    PLAN.md  SPLITS.md  README.md  EVALUATION.md (generated)  HEADLINE.md (hand-written)  HANDOFF.md (this)
    tables/composition_results{,_allcells}.tex       generated LaTeX
    explore.ipynb                       generated by scripts/make_explore.py
    src/stack_compositional/
      contexts.py    load_norman(); build_context(adata, test, train, halves, truth="halves"|"all")
      additivity.py  calibrated(); specific_epistasis_fit(); additivity_scores(); additivity_groups()
      splits.py      s_all_folds(); hold_out_genes(); s_gene_split(); category()
      combine.py     additive / prompt_only / query_only / weighted (+fit_weights, crossfit_weights,
                     weighted_crossfit) / symmetric / residual / Ridge (pseudobulk baseline) /
                     EmbeddingRidge + pair_features (STACK frozen-embedding head) /
                     residual_pearson_scores(ctx, predictions)
      report.py      ROWS, REFERENCE_ROWS, SUBSETS, summary(), markdown_table(), latex_table()
    scripts/
      build_contexts.py        --split s_shared|s_shared_val or --conditions/--halves/--held
      make_additivity_groups.py  -> splits/compositional/additivity_groups.csv
      make_splits.py             -> splits/compositional/s_all_folds.csv, s_gene_*
      make_table.py              -> EVALUATION.md + tables/*.tex (run after every run; warns if
                                    HEADLINE.md's results fingerprint is stale -> rewrite it)
      cache_profiles.py          -> data/processed/compositional/profiles_all.npz
      score_cpu.py               -> CPU baselines on every split, 8 workers (+ behavior.csv)
      make_explore.py            -> explore.ipynb
    tests/  test_report, test_contexts, test_additivity, test_splits (incl. leakage checks on the
            saved files), test_combine
```

**Data flow:**
1. `load_norman`: log1p(counts / ncounts · 1e4), on STACK's genes detected in ≥3 cells (11,789).
2. `build_context` gives an `EvalContext` per split and per scoring mode (truth, control, mean
   baseline, DE tables, the baselines, and the panels `hvg2000` and `stack_genes`).
3. Predictions go in as DataFrames of held-out pairs × genes (expression = `ctrl + δ`; use
   `combine.to_profiles`).
4. `ctx.score(preds)` and `combine.residual_pearson_scores(ctx, preds)` produce long rows, which go
   to `results/compositional/<split>/scores.csv` with a `truth` column.
5. `make_table.py` turns those into `EVALUATION.md` and the LaTeX tables.

**Conventions:**
- Pairs are condition names `"A+B"`; the first gene is the prompt.
- Effects δ = profile − control mean.
- Model names in scores.csv must match `report.ROWS`: `additive`, `weighted`, `ridge`,
  `stack_embed_ridge`, `stack_frozen`, `stack_finetuned`, `stack_both`; references
  `technical_duplicate`, `interpolated_duplicate`.

## 4. Design decisions and why

1. **Use the shared code; keep our own work in `compositional/`.** The same metrics and contexts
   make our numbers comparable to the team's. Check: our halves contexts reproduce Andrew's S-shared
   baseline scores to within 2e-10, and `combine.additive` equals the context's additive baseline
   exactly.
2. **Two scoring modes.**
   - *Halves* (team convention, main result): truth = the first half of each pair's cells; the
     second half is the "technical duplicate", a noise ceiling.
   - *All cells* (robustness check): truth from every cell, no duplicate.

   Reet questioned the duplicate idea, then chose to keep the team halves *and* add the all-cells
   mode. Every table is produced in both modes, with a "wMSE Δ" column.
3. **Main gene panel = 2,000 HVGs** (`scanpy highly_variable_genes`, chosen on training and control
   cells only). The full STACK gene panel is reported too.
4. **Perturbation strength** (notebook Part A) uses the field-standard measures: number of DE genes
   vs control (Wilcoxon, adjusted p < 0.05, as in Miller's `perturbation_strength.py`), E-distance
   in 50 PCs (scPerturb), and ‖δ‖.
5. **Additive vs non-additive comes from published definitions**, after Reet rejected rules I had
   invented (top-200 |δ| residual share, ±0.35 labels):
   - **calibrated score** = (wMSE(guess) − wMSE(duplicate)) / (wMSE(control) − wMSE(duplicate)),
     clipped at 0, computed for the plain sum and for the "stretched" sum
     (specific epistasis: μ_pq = μ₀ + c₁Δ_p + c₂Δ_q + ε, joint OLS);
   - **agreed cut:** top 25% of the plain-sum score = non-additive (cut 0.117); among those, the
     ones whose stretched score is still above the same cut = interaction;
   - **result:** 98 additive / 23 buffering/synergy / 10 interaction;
   - **why one cut:** separate top-25% cuts on each score created a meaningless group of 16 pairs
     ("plain fine, stretched off").
   - Study 4's 9-pair list is noise-driven (e.g. JUN+CEBPA) and is kept for comparison only.
6. **Splits match the question** (`SPLITS.md`):
   - **S-shared:** the team's 26 random test pairs, for comparison only. It has only 6 non-additive
     pairs and 1 interaction pair, too few for our hypothesis.
   - **S-all:** all 131 pairs in both orders, for Q1–Q3. Frozen STACK trains on nothing, so nothing
     can leak. Only the `weighted` arm's two weights are fitted, cross-fitted over 5 folds
     stratified by additivity group.
   - **S-gene:** 5 seeds, each hiding ~11 genes (GEARS-style), for Q4–Q5. Test pairs are labelled
     by how many of their genes appear in training pairs: seen 2/2, unseen 1/2, unseen 2/2.
     - Rules: at least 5 pairs per category, at least 60% of pairs left to train. Validation is
       built the same way inside the training pairs.
     - Categories are counted from the *final* training pairs. Genes outside G can also end up
       unseen; they are listed as `also_unseen` in the meta file.
     - There are two files per seed in the team format (train/test, and train/val), so
       `build_contexts.py --conditions … --held test|val` reads them directly.
7. **Residual Pearson, not residual MSE.** MSE(r̂, r) equals MSE(δ̂, δ) exactly, so a residual MSE
   would just repeat the MSE column. It is computed on the same top-100 DE genes as the shared
   top-gene Pearson. The additive guess has no residual, so its row is "--".
8. **Two different ridges** (proposal lines 94 and 88):
   - **`ridge`** is the *baseline*, on pseudobulk. Per gene, δ_AB ≈ β₀ + β₁(δ_A+δ_B) + β₂·δ_A·δ_B.
     Features are standardized per gene; without that, the product term (~1000× smaller) is
     penalized to zero. One λ, chosen by CV.
     - On S-shared it learns β₁ ≈ 0.73 on responding genes (buffering).
     - Results on HVG, my own run (not in scores.csv): wMSE 0.0135 vs additive 0.0153; residual
       Pearson 0.21.
     - The unscaled version scored a little better (wMSE 0.0123); the scaled one was kept because
       it matches the model as defined.
   - **`stack_embed_ridge`** is a *STACK adaptation level* (frozen-embedding head). Ridge maps
     [e_A+e_B, e_A⊙e_B] to δ_AB, where e_X is the mean STACK cell embedding (1,600-d) of single X's
     cells. The code is done (`EmbeddingRidge`); the embeddings will be computed in step 6. Reet
     chose to add this row.
9. **Weight grid** {0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2}² (includes 1.0, so w = (1, 1) = additive).
   On S-shared it picks (0.7, 0.9).
10. **kNN and PCA-linear are deferred.** They are in the proposal's baseline list but not built yet.
    Ask Reet before adding them.

## 5. Plan for the remaining steps

4. **`behavior.py`** (CPU):
   - per pair-order, least squares on the pair's top-200 DE genes: δ̂_AB ≈ β_P·δ_prompt + β_Q·δ_query;
   - (1, 0) = replacement, (0, 1) = preservation, (1, 1) = additive; residual Pearson = interaction;
   - the same fit on the truth gives Norman's c_A, c_B reference;
   - tests on synthetic cases.

   Before coding, ask Reet whether to set the label thresholds from the published c₁/c₂ convention
   instead of inventing cut-offs.
5. **Contexts and CPU baselines for every split** (full plan: PLAN.md "Step 5 detail"):
   - ~~run `build_contexts.py` for S-all, and for S-gene seeds 0–4 (test and val)~~ done
     2026-12-06 (5.1); 5.2 profile cache, 5.3 parallel scoring (`scripts/score_cpu.py`), 5.4 behavior.csv and 5.6
     tests done; 5.5 tables done (`make_table.py` covers every split). GPU decisions D1–D5 and the
     cluster setup (`compositional/cluster/`, README there) are done. **Step 6 code written (fake-model tests pass); next: Reet runs setup → check → smoke.sh on GPU2.** Step 5 complete; then step 6
     (`stack_run.py`, GPU).**
   - score additive / weighted / ridge with `combine` (fitting on training pairs only);
   - write scores.csv per split and regenerate the tables;
   - add `scripts/run_behavior.py`: fit `behavior.behavior_table` on the measured truth and on
     prompt-only / query-only / additive, both orders, top-200 DE genes (HVG panel), and save
     `results/compositional/<split>/behavior.csv` for S-shared and S-all (Reet, 2026-12-06).

   `make_table.py` currently assumes a single split; it will need per-category tables for S-gene.
   This takes about 7 GB RAM and 10–30 min per split on CPU.
6. **`stack_run.py`** (GPU):
   - STACK generation f(P_A, P_ctrl, Q_B), scored "diff" style as in the STACK tutorial, with
     paired seeds;
   - also compute the single-gene embeddings for `stack_embed_ridge`;
   - smoke test on 3 pairs first.
7. **Q1–Q3 on S-all:** frozen STACK in both orders, plus symmetric; `weighted` uses STACK's
   single-gene predictions with cross-fitted weights.
8. **Q4–Q5 on S-gene:** fine-tuned STACK with and without the order-consistency term, and the
   embedding-ridge head. Choose settings on validation, freeze them in a `PROTOCOL.md`, then run
   on test.
9. **Q6 and write-up:** results by additivity group, the S-shared comparison, the final tables,
   and the README.

**To raise with the team:**
- `de.rank_genes` breaks when only one group is tested (scanpy drops the "group" column).
- Study 4's `icl` arm is the same setup as our `stack_frozen`; agree who reports it.
- The `main.tex` weight grid {0.1…0.9} leaves out 1.0, but the text calls additive w = 1.
- Study 4 combines orders with a median; Exp. 2 uses a mean.
- Study 4's 9-pair "non-additive" list is noise-driven.
- The paper's `tab:composition_results` has 6 rows; ours now has 7 (STACK embedding + ridge).
- Which paper the pasted "reference methods" text comes from: it cites Miller et al. as ref 36,
  so it may be a follow-up rather than `miller2026`. Check the citation.

## 6. Startup checklist for next time

```bash
cd ~/Documents/Github/cs182-finalproject/stack-robustness
git checkout reet && git status            # expect the uncommitted files listed in section 1
source ../envs/.venv/bin/activate           # Python 3.12
python -c "import stack_robustness, stack_compositional"   # both editable installs present
cd compositional && python -m pytest -q     # expect 43 passed
ls ../data/raw/norman ../data/processed/compositional       # h5ad + 24 .npz (s_shared, s_all, s_gene_seed{0-4}[_val]; halves + all)
```
If the data is missing, see `data/README.md` for the download commands, then run (from the repo
root) `python compositional/scripts/build_contexts.py --split s_shared`.

Also run `python scripts/make_table.py` from `compositional/`. If it prints a HEADLINE.md warning,
rewrite HEADLINE.md's interpretations for the new numbers before anything else.

Then:
1. Ask Reet whether to commit the uncommitted step-3 work, and what the message should be.
2. Re-read `PLAN.md` (steps table) and `SPLITS.md`.
3. Propose step 4 (`behavior.py`) as plain numbered steps, and wait for approval.
