# Experiment 2: Combinatorial perturbation prediction — plan

Owner: Reet · Branch: `reet` · Folder: `compositional/` · Dataset: Norman et al. (2019)
Companion docs: [`SPLITS.md`](SPLITS.md) (how data is divided for each question),
[`EVALUATION.md`](EVALUATION.md) (results), [`explore.ipynb`](explore.ipynb) (data exploration).

---

## In short

**The question.** In the Norman dataset, scientists switched on one gene (a "single
perturbation") or two genes at once (a "double perturbation") in human leukemia cells, then
measured how every gene's activity changed. STACK is an AI model that learns from examples it is
shown at prediction time (a "prompt"). We ask: if we show STACK cells with gene A switched on and
hand it cells with gene B switched on, can it predict cells with **both** A and B, even though it
was never trained to do that?

**Why it is hard.** STACK has to keep B's effect, add A's effect, and ideally capture how A and B
interact. Their combined effect is sometimes more, or less, than the sum of the parts.

**What we expect (Hypothesis 2).** Frozen STACK (as released, no extra training) will get some of
the "sum of the parts" right, but may:
- drop one of the two genes;
- miss interactions;
- give a different answer depending on which gene is shown as the prompt and which as the query.

Extra training (fine-tuning), and training that makes both orders agree, might help.

**How we judge it.** We compare against simple methods. The most important is just adding the
two single effects together, which is very strong on this dataset because most pairs really do
add up. So we look separately at the pairs that *don't* add up.

---

## Goals, hypothesis and questions

**Goal.** Test whether STACK can compose two separately observed perturbations in context
(Eq. composition): $\widehat{Q}_{AB} = f_\theta(P_A, P_{\mathrm{ctrl}}, Q_B)$.
- Prompt $P_A$: cells carrying A.
- $P_{\mathrm{ctrl}}$: matched unperturbed prompt cells.
- Query $Q_B$: cells carrying B.
- Target: measured A+B cells.

All effects are mean log-normalized expression minus the control mean.

**Hypothesis 2.**
- Frozen STACK recovers some additive effects, but fails to preserve both perturbations or to
  predict interactions.
- Predictions depend on prompt–query order.
- Fine-tuning, and an order-consistency objective, improve prediction of held-out combinations.

| # | question | models tested | needs training? | split ([SPLITS.md](SPLITS.md)) | key metrics |
|---|---|---|---|---|---|
| Q1 | Can frozen STACK compose at all? | stack_frozen (both orders), additive, weighted, prompt-only (δ_A), query-only (δ_B), control, mean, duplicates | weights only | **S-all** (131 doubles, weights cross-fitted) | wMSE, Pearson Δ, DE AUPRC, direction agreement |
| Q2 | Which behaviour: replacement, preservation, additive, or interaction? | stack_frozen per order | no | **S-all**, 262 pair-orders | β_prompt, β_query, residual Pearson |
| Q3 | Does order matter? Does averaging both orders help? | stack_frozen A→B, B→A, sym | no | **S-all**, paired per pair | paired Δ wMSE (A→B vs B→A), sym vs single order |
| Q4 | Does fine-tuning help on held-out combinations, and does it depend on genes seen in training? | stack_finetuned, stack_embed_ridge, ridge, kNN, PCA-linear, TabPFN, weighted, additive | yes | **S-gene** (5 seeds; seen 2/2, unseen 1/2, unseen 2/2) | wMSE, Pearson Δ, per category |
| Q5 | Does an order-consistency objective help? | stack_finetuned with vs without the consistency term | yes | **S-gene** (+ optional **S-order**) | wMSE, order gap |
| Q6 | Additive vs non-additive pairs: is r_AB recovered? | all | — | inside every split | residual Pearson, wMSE on non-additive pairs |
| ref | Comparability with the team and Study 4 | all | — | **S-shared** (seed-0, 26 doubles) | all shared metrics |

**Baselines** (from the shared Baselines section):
- negative controls: control and mean;
- positive controls: technical and interpolated duplicate (team halves convention, see below);
- direct transfer: prompt-only δ_A (the "replacement" reference) and query-only δ_B (the
  "preservation" reference);
- additive;
- ridge, kNN and PCA-linear;
- TabPFN.

Supervised baselines get the same training doubles and singles as fine-tuned STACK.

**Metrics:** Pearson Δctrl, DE AUPRC, direction agreement, wMSE (primary), Spearman of log-fold
changes, top-gene recovery. All are calibrated against the positive and negative controls (DRF).
Each is reported on the 2,000 HVG panel (chosen without held-out responses) and on the full STACK
gene panel. 95% CIs come from a paired bootstrap over held-out combinations.

**Truth / duplicate halves (decided).**
- Each condition's cells are split 50/50 at random (`splits/norman2019_halves.csv.gz`, the team
  convention).
- Models are scored against the first half.
- The second half is the **technical duplicate**: "predicting" one half of the real cells from the
  other half shows the best score achievable given measurement noise. That makes it a ceiling to
  compare models against.

**Two scoring modes (every model is graded both ways).**

*In short:* the "right answer" for a held-out pair is the average of its measured cells. We grade
in two ways:
- **Halves (main result):** grade against a random half of the cells. The other half acts as a
  repeat experiment, showing the best score achievable given noise.
- **All cells (robustness check):** grade against all the cells. This is less noisy, especially for
  small pairs, but leaves no repeat experiment to compare against.

If both rank the models the same way, our conclusions don't depend on the halving.

*Technical:*

| piece | halves | all cells |
|---|---|---|
| truth profile | mean of first-half cells | mean of all cells |
| DE vs rest (t-test), DE vs control (Wilcoxon) | first half | all cells |
| control, mean, additive baselines; model inputs | identical | identical |
| technical / interpolated duplicate | yes | not definable; shown as "n/a" |
| gap closed / DRF | vs negative controls; DRF from the duplicate | gap closed only |
| non-additive flags | the same flags in both modes, so subsets match | ← |

- Code: `stack_compositional.contexts.build_context(..., truth="halves"|"all")` and
  `scripts/build_contexts.py`.
- Contexts are saved to `data/processed/compositional/<split>_{halves,all}.npz`.
- Scores carry a `truth` column.
- `make_table.py` writes both modes to `EVALUATION.md`, plus the LaTeX tables
  `composition_results.tex` (halves) and `composition_results_allcells.tex`.

---

## Technical details

### Shared setup we reuse (do not change)
| what | where |
|---|---|
| data loading, log-normalization | `scripts/norman_baselines.py`, `stack_robustness.data` |
| truth / duplicate halves | `stack_robustness.baselines.assign_halves`, `splits/norman2019_halves.csv.gz` |
| metrics (12), gap-closed / DRF | `stack_robustness.scoring`, `.metrics` |
| scoring any prediction table | `stack_robustness.evaluation.EvalContext.score` |
| additive, mean, control baselines, interpolated duplicate | `stack_robustness.baselines` |

`ttt/` (Study 4) stays on the branch but is not imported or run. STACK generation code lives in
`compositional/`; `ttt/src/stack_ttt/predict.py` may be used as a reference.

### Arms
| arm | definition | GPU |
|---|---|---|
| `additive` | $\delta_A + \delta_B$ (measured singles) | no |
| `prompt_only`, `query_only` | $\delta_A$; $\delta_B$ | no |
| `weighted` | $w_A\hat\delta_A + w_B\hat\delta_B$, $\hat\delta_X = f(P_X, P_{ctrl}, Q_{ctrl})$; $w\in\{0.1,0.3,…,0.9,1.0,1.2\}^2$ chosen on training doubles only | yes |
| `ridge` (baseline, on pseudobulk) | per gene: $\delta_{AB} \approx \beta_1(\delta_A+\delta_B) + \beta_2\,\delta_A\delta_B + \beta_0$, λ by CV on training doubles | no |
| `knn`, `pca_linear` | kNN on single-effect features; linear model in PCA space (Ahlmann-Eltze et al.) | no |
| `stack_frozen` | $f(P_A, P_{ctrl}, Q_B)$ per order | yes |
| `stack_sym` | $\tfrac12[f(P_A,P_{ctrl},Q_B) + f(P_B,P_{ctrl},Q_A)]$ (Eq. symmetric) | yes |
| `stack_embed_ridge` | frozen-embedding head (proposal, adaptation levels): ridge from $[e_A+e_B,\ e_A\odot e_B]$ to $\delta_{AB}$, where $e_X$ = mean STACK cell embedding (1,600-d) of single X's cells **minus the mean embedding of control cells** (D4); λ by CV on training doubles (`combine.EmbeddingRidge`; embeddings computed in step 6). Ridge only, no MLP (D4) | embeddings only |
| `stack_finetuned` (± consistency) | LoRA fine-tuning with Study 1's recipe (D2) on training doubles, both orders (+ λ·‖f(A→B) − f(B→A)‖² for Q5); settings chosen by wMSE on S-gene validation (D3) | yes |

STACK outputs are scored "diff" style, as the STACK tutorial does: the observed query profile,
plus generation with the prompt, minus generation with a control prompt, with seeds paired. Raw
scores are kept as well.

### Decisions for the GPU steps (Reet, 2026-12-06), adopted from Study 1

*In short:* teammate Soo's Study 1 (cell-line transfer, `origin/Soo:results/cellline/full/METHODS.md`)
already fine-tunes STACK and selects settings on validation. We reuse its recipe, scaled down
for our much smaller data, so the two studies are comparable.

| id | decision |
|---|---|
| D1 | `stack_ttt`'s generic parts (LoRA injection, STACK's loss/objective, windows, `generate`, `mean_log_profile`, embeddings) may be imported, as in Study 1. No TTT arm is ever run. |
| D2 | `stack_finetuned`: LoRA rank 8 / alpha 16, STACK's post-training loss with the frozen model as teacher, AdamW lr 3e-4, cosine schedule. Scaled down from Study 1's 40k steps to a few thousand (we have ~85 training pairs per seed, not 8,805 genes), with validation every few hundred steps. Scope (final block vs all cross-cell attention) is chosen on validation. |
| D3 | Every setting (best step, scope, raw vs diff, consistency weight λ) is chosen by **wMSE on S-gene validation pairs**, not by training loss. Study 1 found loss-based selection was driven by an untrained term. Settings are then frozen in `PROTOCOL.md` and test is run once. On S-all (no validation set), STACK's output is fixed beforehand as "diff", with "raw" reported alongside. |
| D4 | The embedding head uses control-subtracted embeddings e(X) − e(ctrl) and stays **ridge only**. With ~85 training pairs, an MLP (~1.3M weights) would overfit; Study 1's MLP did not beat "no change" even with 8,805 genes. |
| D5 | GPU runs happen directly on the shared GPU machine with a GPU number, modelled on Soo's scripts (`origin/Soo:results/cellline/full/scripts/`, copied and adapted, not merged). Reet uses their own conda env built from Soo's env files (`compositional/cluster/env/`). The 3-pair smoke test runs on the cluster. |

**Cluster setup (done 2026-12-06):** `compositional/cluster/`:
- `env/` holds Soo's env files, unchanged;
- `setup.sh` builds the env `stack-comp` from Soo's yml, installs our packages `--no-deps`, checks
  them and runs the tests;
- `common.sh` is adapted from Soo's;
- `check.sh` is the pre-flight check;
- `README.md` covers copying data, the checkpoint, and running in tmux on a free GPU.

Nothing has run on GPU2 yet.

Not adopted: the MLP head; scoring with the two perturbed genes removed (open idea, revisit if
STACK's scores look inflated by the strongly activated target genes).

### Non-additive analysis
- $r_{AB} = \delta_{AB} - (\delta_A + \delta_B)$; $\hat r_{AB} = \hat\delta_{AB} - (\delta_A+\delta_B)$.
- $\mathrm{MSE}(\hat r, r) = \mathrm{MSE}(\hat\delta, \delta)$ exactly, so we report **residual
  Pearson**, $\mathrm{corr}(\hat r, r)$, on each pair's top-100 DE genes.
- Additive / buffering-synergy / interaction groups come from the additivity ruler (calibrated wMSE of the plain and stretched sums); see SPLITS.md.

### Behaviour classification (Q2)
- Per pair-order, fit by least squares on the top-200 DE genes:
  $\hat\delta_{AB} \approx \beta_P\delta_{prompt} + \beta_Q\delta_{query}$.
- (1, 0) → replacement; (0, 1) → preservation; (1, 1) → additive; residual Pearson → interaction.
- The same fit on the truth gives the reference: Norman et al.'s $c_A, c_B$ plot.
- Code: `stack_compositional.behavior` (`behavior_table`, `top_de_genes`, `both_orders`).
- **Decided 2026-12-06: no labels.** We report β_P, β_Q, R² and residual Pearson as numbers and
  plot them next to the truth's values for the same pair. No pair-order gets a category name.

#### Note for later: what each behaviour looks like (to help decide on labels)

*In short:* β_prompt is how much of the prompt gene's effect (A) is in the prediction, and β_query
is how much of the query gene's effect (B). Residual Pearson asks whether the prediction got the
part of A+B that is not a simple sum.

| behaviour | β_prompt | β_query | residual Pearson | synthetic example (tests) |
|---|---|---|---|---|
| replacement (copies the prompt) | ≈ 1 | ≈ 0 | low; NaN only if exactly additive | `prompt_only` → (1, 0) |
| preservation (keeps the query) | ≈ 0 | ≈ 1 | low | `query_only` → (0, 1) |
| additive (sum of both) | ≈ 1 | ≈ 1 | NaN (no residual) | `additive` → (1, 1) |
| buffering (dampened sum) | < 1 | < 1 | — | `weighted(0.7, 0.4)` → (0.7, 0.4) |
| synergy (amplified sum) | > 1 | > 1 | — | — |
| interaction (captures the non-sum part) | any | any | high (→ 1) | the truth itself → 1.0 |

**Real reference values** (my run, 2026-12-06, measured truth on S-shared, HVG panel, top-200 DE
genes; these are Norman's c₁, c₂ for each pair):
- Close to additive (1, 1): KLF1+TGFBR2 (0.96, 0.91), TMSB4X+BAK1 (0.93, 1.05),
  ZBTB10+ELMSAN1 (1.07, 0.85).
- Buffering, both below 1: PTPN12+OSR2 (0.44, 0.52), KIF18B+KIF2C (0.73, 0.55; R² only 0.28, so
  the sum explains little), DUSP9+PRTG (0.71, 0.81).
- Synergy, both above 1: FOXA3+FOXF1 (1.22, 1.14), CBL+PTPN12 (1.05, 1.22).
- **One gene dominates, the other is shrunk**: JUN+CEBPA (0.37, 1.12), AHR+KLF1 (0.42, 1.01),
  SGK1+S1PR2 (0.45, 1.30), DUSP9+ETS2 (0.86, 0.23). These *look like* "replacement" or
  "preservation" even in the real cells, which is Norman's "dominance" pattern. So a STACK
  prediction with β = (1, 0) is not automatically wrong. It has to be compared with the truth's β
  for the same pair.
- Interaction group: MAP2K6+SPI1 (0.86, 0.57).

Things to keep in mind when choosing labels:
- Several pairs in the "additive" group (from the additivity ruler) have β far from (1, 1). The
  ruler measures error, while β measures shape, so the two can disagree. Using a fixed distance
  from (1, 1) would mislabel these pairs.
- The fair comparison is probably STACK's (β_P, β_Q) against the truth's (c₁, c₂) for the same pair,
  rather than against the ideal points (1, 0), (0, 1) and (1, 1).
- `prompt_only` has a median residual Pearson of 0.18, not 0. Its residual is −δ_B, which lines up
  a little with real buffering. So a small positive residual Pearson does not mean the model
  captured an interaction; compare against this floor.
- Swapping the order (A+B vs B+A) swaps β exactly (checked to 1e-15). For STACK, any difference
  between the two orders is a real order effect (Q3).

### Evaluation table (auto-updated)
`scripts/make_table.py` reads every split's scores and rewrites `EVALUATION.md` and `tables/*.tex`.
`HEADLINE.md` is written by hand: the same sections and tables, with an interpretation and one
headline per table, and a summary at the top. It records the results fingerprint it was written for,
and `make_table.py` warns when the results change. **Rewrite HEADLINE.md after every run that
changes the fingerprint** (current: `e07a5296e6dd`, 2026-12-06, CPU baselines only).

### Things to raise with the team
1. Study 4's `icl` arm uses the same setup as `stack_frozen`. Agree who reports it.
2. The `main.tex` weight grid is {0.1…0.9}, but the text calls additive the w = 1 case. Our grid
   includes 1.0.
3. Study 4 combines the two orders with a median; Exp. 2 uses a mean (as written).
4. "Residual error" measured as MSE would duplicate the MSE column, so we report residual Pearson.
5. Study 4's list of 9 "non-additive" pairs ranks pairs by additive wMSE on the test truth. It
   includes JUN+CEBPA (54 cells, residual share 0.035) and leaves out CEBPB+PTPN12 (0.36). We
   propose a noise-aware definition instead (SPLITS.md).
6. Environment: `envs/.venv` was recreated with Python 3.12; all tests pass on it.

---

## Steps (one at a time, approval after each)

| # | step | GPU / data | status |
|---|---|---|---|
| 0 | Branch `reet` up to date with shared code; `envs/.venv` set up; 57 shared tests pass | no | done |
| 1 | This plan | no | done |
| 2 | Folder skeleton, `EVALUATION.md` + LaTeX table, `report.py` + `make_table.py` (+5 tests) | no | done |
| 2.5 | `../data/` folder; download Norman + vocab; first `explore.ipynb` | data | done |
| 2.6 | Split design (`SPLITS.md`), goals and questions (this file), `explore.ipynb` by question | data, CPU | done, awaiting review |
| 2.6b | Second scoring mode, truth from all cells: `contexts.py`, `build_contexts.py`, both modes in `make_table.py`, tests; checked on S-shared | data, CPU | done |
| 2.6d | Additivity ruler (`additivity.py` + tests; notebook Part B / Q2 / Q6 on scoring genes) | data, CPU | done |
| 2.6e | Cutoff agreed: top 25% of the plain-sum score = non-additive; same cut splits buffering/synergy vs interaction → 98 / 23 / 10 (`splits/compositional/additivity_groups.csv`); groups wired into `make_table.py` | data, CPU | done |
| 2.7 | Generate split files: `splits/compositional/` (S-all folds, S-gene seeds, non-additive flags) + tests | data, CPU | done |
| 3 | `combine.py` (additive, weighted, symmetric, residual, ridge, kNN, PCA-linear) + tests | no | done (kNN, PCA-linear deferred) |
| 4 | `behavior.py` + tests (numbers only, no labels; note for later in Behaviour section) | no | done |
| 5 | Scoring contexts per split + CPU baselines → first table rows (sub-steps below; details in "Step 5 detail") | data, CPU | done 2026-12-06 |
| 5.1 | Build contexts for S-all and S-gene seeds 0–4 (test + val), both truth modes, 3 in parallel; wrote `splits/compositional/s_all_conditions.csv` (131 doubles test, 105 singles train) | data, CPU | done 2026-12-06 (~38 min) |
| 5.2 | Cache every condition's average profile once → `data/processed/compositional/profiles_all.npz` (`scripts/cache_profiles.py`) | data, CPU | done 2026-12-06 (12 s) |
| 5.3 | `scripts/score_cpu.py`: one worker per split, 8 in parallel, 1 thread each. S-gene: `weighted` + `ridge` fitted on training pairs. S-all: `weighted` (5-fold cross-fit) + `prompt_only` + `query_only`. Both truth modes + residual Pearson; append to each `scores.csv` (replacing old rows for the same models) | CPU | done 2026-12-06 (33 s, 8 workers) |
| 5.4 | `behavior.csv` for S-all and S-shared: truth + prompt-only / query-only / additive, both orders, top-200 DE genes (HVG) | CPU | done 2026-12-06 |
| 5.5 | `make_table.py`: one table per split; S-gene by category (seen 2/2, unseen 1/2, unseen 2/2), averaged over the 5 seeds; regenerate `EVALUATION.md` + LaTeX | no | done 2026-12-06 |
| 5.6 | Tests: parallel run = serial run on one split; fitting never sees held-out pairs (poisoned-truth check) | no | done 2026-12-06 |
| 6 | `stack_run.py`: STACK generation + diff scoring; smoke test on 3 pairs | GPU | code done 2026-12-06 (`src/.../stack_run.py`, `scripts/stack_run.py`, `cluster/smoke.sh`, `cluster/s_all.sh`; 6 fake-model tests); **smoke test on GPU2 pending (Reet)** |
| 7 | Q1–Q3 on S-all (frozen STACK, both orders, singles for `weighted`) | GPU | |
| 8 | Q4–Q5 on S-gene: fine-tuned STACK (± consistency); validation, then freeze `PROTOCOL.md`, then test | GPU | |
| 9 | Q6 analysis, S-shared reference, `make_table.py`, results into `README.md`; commit | no | |

### Step 5 detail

**In short:** before we can compare any model, every split needs its grading kit (5.1, done).
After that, the simple non-STACK methods are run and scored on every split (5.2–5.6, still to
do). The slow part, the DE tests, is already finished and saved, so the rest should take
minutes.

**5.1 — done 2026-12-06 (my run).**
1. Wrote `splits/compositional/s_all_conditions.csv` so S-all fits the team's file format. Test is
   all 131 doubles, and train is the 105 singles. There are no training doubles, because S-all
   trains on nothing.
2. Ran `scripts/build_contexts.py` for 11 splits, 3 at a time (each peaks at about 7 GB RAM). The
   wall-clock time was about 38 minutes, of which S-all alone took 25 (it has 131 pairs).
3. Checks:
   - every split exited with code 0;
   - each context holds exactly the held-out pairs from its split file, in both modes;
   - the validation contexts never loaded the test pairs.
4. Outputs:
   - 22 contexts in `data/processed/compositional/<split>_{halves,all}.npz` (763 MB, git-ignored);
   - reference-prediction scores in `results/compositional/<split>/scores.csv`;
   - logs in `results/compositional/logs/`.

   Median wMSE, HVG panel, halves mode:

   | split | held-out pairs | additive | technical duplicate (ceiling) | control (floor) |
   |---|---|---|---|---|
   | s_all | 131 | 0.0157 | 0.0035 | 0.187 |
   | s_gene_seed0 / val | 45 / 33 | 0.0147 / 0.0157 | 0.0031 / 0.0035 | 0.140 / 0.237 |
   | s_gene_seed1 / val | 46 / 32 | 0.0124 / 0.0113 | 0.0029 / 0.0039 | 0.164 / 0.137 |
   | s_gene_seed2 / val | 49 / 28 | 0.0194 / 0.0140 | 0.0033 / 0.0025 | 0.198 / 0.225 |
   | s_gene_seed3 / val | 49 / 31 | 0.0202 / 0.0116 | 0.0029 / 0.0033 | 0.230 / 0.157 |
   | s_gene_seed4 / val | 49 / 32 | 0.0173 / 0.0116 | 0.0030 / 0.0044 | 0.152 / 0.139 |

   On every split, additive is about 4–6× worse than the ceiling and about 10× better than
   control.

**5.2–5.6 — still to do (parallel plan).**
1. **5.2 Cache once (done).** Read the 699 MB data file a single time and save every condition's
   average profile to `profiles_all.npz` (`.npz` rather than parquet, since pyarrow isn't installed).
   Result: 237 conditions (131 doubles, 105 singles, control) × 11,789 genes, 16 MB, 54–(median 354)
   cells per condition. Check: control and additive rebuilt from the cache equal every saved
   context's exactly (max difference 0, all 12 splits). It supplies the single-gene effects (inputs for every
   method) and the training-pair targets (for fitting `weighted` and `ridge`). No worker reads the
   big file again.
2. **5.3 Score in parallel.** `ProcessPoolExecutor` runs one worker per split, 8 at a time, each
   limited to 1 numeric thread so they don't compete for the 10 cores. A worker:
   - loads its two contexts and the cache;
   - fits its methods on training pairs only;
   - scores in both truth modes, plus residual Pearson;
   - rewrites its `scores.csv`, keeping the reference rows and replacing any older rows for the
     same models, so re-runs are safe.
3. **5.4 Behaviour.** The S-all and S-shared workers also write `behavior.csv` (see the Behaviour
   section above).
4. **5.5 Tables.** Run serially, last. `make_table.py` currently assumes one split; extend it to
   per-split tables and S-gene per-category tables averaged over the seeds.
5. **5.6 Tests.** Written first:
   - the parallel run matches a serial run on one split;
   - poisoning held-out truth does not change the fitted weights or ridge.

**5.3, 5.4, 5.6 — done 2026-12-06 (my run).**
1. Code: `src/stack_compositional/cpu_baselines.py` (`predict_split`) and `scripts/score_cpu.py`
   (12 splits, 8 workers, 33 s wall-clock; log in `results/compositional/logs/score_cpu.log`).
   Chosen settings per split are in `results/compositional/<split>/fit_info.json`.
2. Settings are chosen on the HVG panel: the `weighted` weights by plain MSE; ridge's λ by CV on HVG,
   then refitted for every gene with that λ.
3. Checks:
   - S-shared run serially and in the pool gave identical `scores.csv` and `behavior.csv`, which
     also shows that re-running is stable;
   - the reference rows in every `scores.csv` are unchanged;
   - tests (4 new in `tests/test_cpu_baselines.py`) poison the held-out truth and confirm the fits
     don't move;
   - 55 tests pass in total.
4. S-shared reproduces November's numbers: w = (0.7, 0.9), ridge wMSE 0.0135 vs additive 0.0153.
5. First results (median wMSE, HVG, halves):

   | split | additive | weighted | ridge | residual r: weighted / ridge |
   |---|---|---|---|---|
   | s_shared | 0.0153 | 0.0164 | 0.0135 | 0.29 / 0.21 |
   | s_all | 0.0157 | 0.0161 | — | 0.25 / — |
   | s_gene seeds 0–4 (test) | 0.0124–0.0202 | 0.0131–0.0242 | 0.0133–0.0446 | −0.33…0.55 / −0.12…0.48 |
   | s_gene seeds 0–4 (val) | 0.0113–0.0157 | 0.0118–0.0156 | 0.0153–0.0739 | −0.04…0.55 / 0.07…0.33 |

   Things noticed, for discussion:
   - Ridge is unstable on S-gene. It is sometimes 3–6× worse than additive (seed4_val 0.074,
     seed4 0.045, seed0 0.032), and the chosen λ varies from 0.01 to 316.
   - `weighted` almost always picks shrinkage (0.7 or 0.9), but in the median it is not better
     than additive on S-all. The weights minimise mean MSE on HVG, while the table shows median
     wMSE.
   - S-all's behaviour file: the truth's median β is (0.9, 0.9), so real pairs are slightly
     buffered on average.

**5.5 — done 2026-12-06.**
1. `scripts/make_table.py` now reads every split. `EVALUATION.md` is organised by question:
   - S-all (Q1–Q3), by additivity group;
   - S-gene test (Q4–Q5): all pairs, each category and non-additive pairs, as the mean over 5
     seeds of the per-seed medians;
   - S-gene validation;
   - S-shared (reference);
   - appendix on the full STACK gene panel.

   HVG is the main panel. Both truth modes are shown.
2. `report.py` gains `TRANSFER_ROWS` (prompt-only / query-only, never bolded) and `seed_mean`;
   `latex_table` takes `label` and `note`.
3. LaTeX (`tables/`):
   - `composition_results.tex` (S-gene test, seed mean, halves; **now the main table**,
     previously S-shared);
   - `_allcells.tex`;
   - `_sall.tex` (S-all with the transfer references);
   - `_sgene_val.tex` and `_sshared.tex` (one table per split);
   - `_stackgenes.tex` (appendix).

   All of them now include a **wMSE** column (Reet, 2026-12-06). `EVALUATION.md` has a contents
   table, numbered sections (1 S-all, 2 S-gene test, 3 S-gene validation, 4 S-shared, 5 appendix),
   a fact box per split, and every table title repeats its split name.
4. Check: one cell (ridge wMSE, unseen 2/2) recomputed by hand matches (0.0167).
5. Headline (S-gene test, halves, HVG, median wMSE): additive 0.0168, weighted 0.0164, ridge
   0.0239. On non-additive pairs: additive 0.0466, weighted 0.0292, ridge 0.0230. So the fitted
   methods help where pairs don't add up, and ridge's instability is mostly on seen 2/2 and
   unseen 1/2 pairs.

**Decisions recorded:**
- S-all trains on nothing, so its mean baseline and HVG panel come from singles and control
  cells only.
- S-all gets no `ridge`. Ridge is a supervised baseline for Q4 on S-gene.
- The full STACK-gene panel is still computed, since it costs nothing extra (DE runs on all genes
  anyway). HVG is the headline result; **the STACK-gene panel goes in an appendix table** (Reet,
  2026-12-06).

### How we check it works
- Unit tests: weighted with w = (1, 1) equals additive; the residual of the additive prediction is
  0; symmetric of identical inputs returns the input; ridge recovers additive coefficients on
  synthetic additive data; the behaviour classifier labels synthetic cases correctly; no split leaks
  test doubles into training or validation.
- Our `additive` row on S-shared must equal the shared baseline in `results/norman_baselines/scores.csv`.
- Frozen STACK on S-shared should be close to Study 4's `icl` row (median wMSE ≈ 0.017).
