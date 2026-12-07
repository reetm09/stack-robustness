# Study 1: adapting STACK across cell lines on X-Atlas/Orion (HEK293T → HCT116)

Methods summary and scripts as run on 2026-12-05/06. Three adaptation strategies are compared on
the same split, the same cells, the same normalization and the same scored gene panel.

## 1. Data and split

- Dataset: X-Atlas/Orion (Xaira), genome-wide CRISPRi Perturb-seq in HEK293T (223 batch files) and
  HCT116 (109 batch files), 332 parquet files, 118 GiB, read from local disk.
- Task: predict each knocked-down gene's **HCT116** response from its **HEK293T** cells.
- Split (`cellline/splits/xatlas_orion/split.json`, seed 0): **70 / 15 / 15 held-out perturbations**
  (knocked-down genes): 8,805 train / 1,887 validation / 1,887 test perturbations; 5,740 excluded
  (<100 cells in a line). A perturbation's cells all belong to its stage. This is a split of
  perturbation labels, not of the measured genes (the readout, §2).
- Controls: non-targeting cells, split into separate train / val / test pools per line; each stage
  uses only its own pool.
- Eligible cells (all methods): ≤256 cells per perturbation and line (seeded sample), ≤2,000
  controls per pool. Each method then uses these pools differently (§4, table).

## 2. Genes: model vocabulary and scored panel

- STACK's vocabulary: 15,012 genes. X-Atlas measures 38,606 genes.
- Matching is by symbol, case-insensitive, **with HGNC renaming** (`--hgnc hgnc_complete_set.txt`,
  255 renames such as AARS→AARS1): **14,955 vocabulary genes are measured**; 57 remain unmeasured
  (stored as 0). Without HGNC renaming only 14,700 match.
- `--hgnc` is used in every run: fine-tuning, prediction and the MLP's embedding pass.
- **Scored panel: the same 14,955 measured genes for all three methods**
  (`data/panels/xatlas_measured_hgnc.txt`, built by `scripts/make_panel.py`; the 57 unmeasured genes
  are listed in `xatlas_measured_hgnc_summary.json`). Unmeasured genes are never scored: their truth
  is always 0. In the pilot (before HGNC renaming, 312 unmeasured genes), frozen STACK predicted up to
  0.55 (log scale) on them and the fine-tuned model ≤0.035 after 500 steps, i.e. fine-tuning learns to
  output 0 there, which would reward it for an artefact if they were scored.
- The panel is the readout (profile columns); it is not split. Every perturbation is scored on all 14,955 genes.

## 3. Profiles and normalization (shared)

Every profile is the mean over cells of log1p(counts / library × 10⁴), where library = the cell's
`total_counts` over **all** X-Atlas genes (`stack_ttt.predict.mean_log_profile`; in `load_stage`
this is `cells.library`). Predictions, MLP targets and the scorer all use this scale.

## 4. The three strategies

### A. Zero-shot (released STACK, no training)
- Model: Stack-Large-Aligned checkpoint, frozen (`load_finetuned(ckpt, None)`).
- For each gene g: prompt = g's HEK293T cells; query = 384 HCT116 control cells (the same cells and
  seeds for every gene and every model). STACK generates the query cells as if g were knocked down.
- Profiles per gene (median over 2 draws, T = 1 generation step), both saved in every file:
  - `raw`: profile of the generated cells.
  - `diff`: observed query profile + generated(prompt g) − generated(control prompt), seeds paired;
    the control prompt is the stage's HEK293T controls. Cancels shifts STACK applies whatever the prompt.
- Default prediction settings (no `--no-control-prompt`), so `raw` vs `diff` is chosen at scoring time.

### B. Frozen STACK embeddings + MLP
- STACK stays frozen and acts as a feature extractor; only a new head is trained.
- Input per gene: e(g) = mean frozen-STACK cell embedding of g's HEK293T cells − mean embedding of
  the stage's HEK293T controls (unmatched controls, same 2,000-cap pool as the other methods).
  Embeddings via Andrew's `stack_ttt.retrieval.mean_embeddings`: windows of ≤512 cells holding
  one condition only, every cell a fully observed prompt cell (embedding dim 1,600).
- Target per gene: δ(g) = profile(g's HCT116 cells) − profile(the stage's HCT116 controls), over the
  14,955 panel genes, normalized as in §3.
- Head: MLP, input standardized on training genes; 1–2 hidden layers (GELU, dropout); **direct
  14,955-gene output (no PCA)**; MSE loss; AdamW, lr 1e-3, batch 128; early stopping (patience 30)
  on validation MSE.
- Grid: width {256, 512} × depth {1, 2} × dropout {0, 0.2, 0.5} × weight decay {0.01, 0.1, 1};
  selected by lowest validation MSE of δ.
- Output: profile = observed profile of the same 384 query cells as STACK + δ̂(g), the same
  construction as STACK's `diff`; written in the same `predictions_*.npz` format (stored under both
  `raw` and `diff`).

### C. STACK + LoRA fine-tuning
- Base STACK (217.8 M parameters) frozen; LoRA rank 8, alpha 16 on cross-cell attention
  (`layers.0–8.gene_attn.{qkv,proj}`) and the decoder (`output_mlp.0/.3`): ~1.0 M trainable
  parameters (0.46%). The unmasking classifier f_CLS is frozen (`--freeze-cls`).
- Each step: one window of 512 cells for one random training gene g: 128 prompt slots = g's HEK293T
  cells; 384 query slots = HCT116 controls in, g's HCT116 cells as truth. A random share (0–94%)
  of query slots after the prompt is revealed as context; with `--reveal prompt` these show more
  HEK293T g cells, as at inference.
- Loss = STACK's own post-training (in-context fine-tuning) loss, component for component:
  energy distance in gene space (on the window's 1,000 most variable target genes) and in embedding
  space (against the frozen base model as teacher) + negative-binomial masked reconstruction +
  sliced-Wasserstein regularizer (+ f_CLS term, inactive when frozen).
  For comparison, STACK's pretraining loss is masked reconstruction (20–80% of genes) + sliced
  Wasserstein only.
- Optimization: AdamW, lr 3e-4, cosine schedule with 10% warmup, weight decay 0.01.
- **40,000 steps** (≈4.5 windows per training gene). The training loss is monitored every 2,000 steps
  on a fixed **200-gene** validation subset (stage 1 of validation). The library keeps the step with
  the lowest total loss as `adapter_best.pt`: that was **step 10,000**, but the total includes the
  frozen f_CLS term, which cannot train and fluctuated (0.85–1.28); energy distance kept falling to
  step 40,000. Both adapters, **step 10,000** and **step 40,000** (`adapter.pt`), therefore predict all
  1,887 validation genes, and the step is chosen by the scoring rule of §5 (stage 2 of validation).

### Inputs and targets compared

| | LoRA (C) | MLP (B) |
|---|---|---|
| Genes, source cells, target cells, controls, normalization | same | same |
| Input form | individual cells (prompt window + query controls) | one summary vector per gene |
| Target form | individual target cells, matched as a distribution | mean change per gene |
| Loss | energy distance + reconstruction + sliced Wasserstein | MSE |
| Trained | LoRA adapters inside STACK | a new head; STACK unchanged |
| Scored output | per-gene mean profile on 14,955 genes | same |

## 5. Selection and evaluation protocol

**Metrics follow the Stack paper** (Dong et al., 2026, §4.6.3), which reports cell-eval v0.6.6
metrics and no single primary metric. Its five core metrics are computed here from pseudobulk
profiles, because the MLP produces profiles rather than cells:

| Stack core metric | Computed as | Implementation |
|---|---|---|
| Pearson Delta | Pearson of predicted vs true change from control, all panel genes | `pearson_deltactrl` (Andrew's scorer) |
| DE Spearman LFC | Spearman of predicted vs true change within the true DE genes | `spearman_deltactrl_de` |
| PR-AUC | true DE genes ranked by |predicted change| | `de_pr_auc` |
| DE overlap accuracy | share of the N true DE genes among the N largest |predicted changes| | `de_overlap` (added) |
| Spearman effect size | Spearman across perturbations of true DE-gene count vs predicted effect size (L2 norm of the predicted change) | `spearman_effect_size` (added) |

- **DE is called on observed cells only**: Wilcoxon rank-sum of each perturbation's HCT116 cells vs
  the stage's HCT116 control pool, Benjamini-Hochberg, adjusted p < 0.05 (as in cell-eval). A t-test
  vs all other perturbed cells gives the wMSE weights and top-100 genes of Andrew's other metrics.
- **Reference (fixed after the first validation pass):** each change is measured against its own
  reference: the truth's against the stage's 2,000-cell HCT116 control pool, each prediction's against the
  384 query cells it started from, and the **mean baseline** = mean training change (training truth −
  training control pool). Measuring truth and baselines against the same 384 query cells (the first
  version, as in Andrew's scorer) shared the query cells' sampling noise with every truth change and
  inflated the mean baseline's Pearson Δ (0.556 → 0.014 once fixed; `eval/diagnose_val.json`).
- **Ranking subset:** the rule is applied to perturbations with ≥10 true DE genes, and to all
  perturbations; both are reported (56% of perturbations have no DE genes, so medians over all are
  degenerate for the DE-based metrics).
- **Profile:** `diff` (Stack's "synthetic control"), fixed in advance; `raw` is reported as a check.
- **Aggregation:** median over perturbations, except Spearman effect size (one value across
  perturbations).
- **Decision rule (Stack's "ranking first in N of M evaluations"):** the model ranked first on the
  most of the five core metrics wins; ties are broken by mean rank. The same rule picks LoRA step
  10,000 vs 40,000 on validation. Also reported: wMSE, MSE, Pearson Δ on the top-100 DE genes, Pearson
  Δ vs the mean baseline, direction agreement, gap closed vs the control and mean baselines.
- **Knocked-down gene:** every metric is reported with it and without it (each perturbation scored on
  the panel minus its own gene).
- **Validation in two stages:** (1) within-model training choices (LoRA monitoring on 200 genes,
  MLP grid by validation MSE of the change); (2) between-model and LoRA-step choices on all 1,887
  validation genes with the rule above.
- **Test:** predicted for all models before scoring, but scored **once**, after all validation
  choices are fixed (`eval_build.py --final`).
- The scorer is an **interim** X-Atlas `EvalContext` built from Andrew's code (`scripts/eval_build.py`,
  `scripts/eval_score.py`), to be checked against a teammate's version.
- **Supplementary:** cell-eval v0.6.6 itself on the two STACK models (zero-shot and LoRA), using cells
  regenerated with the same query cells and seed (one draw) and cells generated from the control
  prompt as Stack's synthetic control (`gen_cells.py`, `celleval_run.py`; separate `celleval`
  environment with `pdex==0.1.28`, the newest `pdex` compatible with cell-eval 0.6.6).

## 6. Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `common.sh` | Shared environment and data options (`--hgnc`, caps, data path from `XATLAS_DATA`) |
| `make_panel.py` | Builds the 14,955-gene panel, alias list and summary |
| `plan_check.sh` | Full-scale `--plan-only` check (counts, no data read, no GPU) |
| `run_zeroshot.sh <gpu>` | A: predict validation genes with released STACK |
| `run_finetune.sh <gpu>` | C: 40k-step LoRA fine-tune, then predict validation genes (steps 10k and 40k) |
| `run_predict_test.sh <gpu>` | A and C: predict the test genes (zero-shot, LoRA 10k, LoRA 40k) |
| `mlp_features.py` | B: embeddings, targets and query profile for one stage (refuses test truth) |
| `mlp_train.py` | B: MLP grid, selection on validation, validation predictions |
| `mlp_predict.py` | B: predictions from a saved MLP for one stage |
| `run_mlp.sh <gpu> <out> [subset flags]` | B: train and val features in parallel (each job checked), then the MLP |
| `run_mlp_test.sh <gpu> <out> [subset flags]` | B: test features and test predictions, as a separate explicit step |
| `eval_build.py`, `run_eval_build.sh <stage>` | Interim X-Atlas scorer for one stage (test needs `--final`) |
| `eval_score.py` | Scores all models, ranks them by the Stack rule, with and without the knocked-down gene |
| `gen_cells.py`, `celleval_run.py`, `run_celleval_val.sh <gpu> <model>` | Supplementary cell-eval on generated cells |

The scripts call the team's code (`stack_cellline` on branch `stephen` @ `7bfb8d0`, and Andrew's
`stack_ttt` / `stack_robustness`), which is not included here. Scripts are deliberately without comments.
The data directory in `common.sh` is read from the `XATLAS_DATA` environment variable.

## 7. Run status (2026-12-07, UTC)

| Step | Status |
|---|---|
| A. Zero-shot, validation + test | Done |
| C. LoRA 40k, training + validation + test | Done; step 40,000 chosen on validation (first in all four views) |
| B. MLP, training + validation + test | Done |
| Interim scorer, validation | Done (`eval/score_val/`) |
| **Test, scored once** (`run_test_final.sh 40k --final`) | Done 12:16: **winner frozen STACK + MLP** in all four views (`eval/score_test/`) |
| Supplementary cell-eval, validation (zero-shot vs LoRA 40k) | Done (`celleval_val/`); pdex DE run in 12 shards with global BH (identical to cell-eval's own DE) |

Predictions: on Box (`PREDICTIONS.md`). Results summary: `summary.md`.
