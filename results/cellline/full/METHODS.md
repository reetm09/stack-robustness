# Study 1: adapting STACK across cell lines on X-Atlas/Orion (HEK293T → HCT116)

Methods summary and scripts as run on 2026-12-05/06. Three adaptation strategies are compared on
the same split, the same cells, the same normalization and the same scored gene panel.

## 1. Data and split

- Dataset: X-Atlas/Orion (Xaira), genome-wide CRISPRi Perturb-seq in HEK293T (223 batch files) and
  HCT116 (109 batch files), 332 parquet files, 118 GiB, read from local disk.
- Task: predict each knocked-down gene's **HCT116** response from its **HEK293T** cells.
- Split (`cellline/splits/xatlas_orion/split.json`, seed 0): **70 / 15 / 15 by knocked-down gene**:
  8,805 train / 1,887 validation / 1,887 test genes. 5,740 genes excluded (<100 cells in a line).
  Whole genes are held out, never cells.
- Controls: non-targeting cells, split into train / val / test pools per line; each stage uses its own pool.
- Caps (all methods): ≤256 cells per gene and line (seeded sample), ≤2,000 controls per pool.

## 2. Genes: model vocabulary and scored panel

- STACK's vocabulary: 15,012 genes. X-Atlas measures 38,606 genes.
- Matching is by symbol, case-insensitive, **with HGNC renaming** (`--hgnc hgnc_complete_set.txt`,
  255 renames such as AARS→AARS1): **14,955 vocabulary genes are measured**; 57 remain unmeasured
  (stored as 0). Without HGNC renaming only 14,700 match.
- `--hgnc` is used in every run: fine-tuning, prediction and the MLP's embedding pass.
- **Scored panel: the same 14,955 measured genes for all three methods**
  (`data/panels/xatlas_measured_hgnc.txt`, built by `scripts/make_panel.py`; the 57 unmeasured genes
  are listed in `xatlas_measured_hgnc_summary.json`). Unmeasured genes are never scored: their truth
  is always 0, and fine-tuning learns that trivially.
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
- **40,000 steps** (≈4.5 windows per training gene), validation every 2,000 steps on a fixed
  200-gene validation subset; the best-step adapter is kept (`adapter_best.pt`) and predicts
  all 1,887 validation genes as in A.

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

- Everything is chosen on the 1,887 **validation** genes (best LoRA step, MLP settings, `raw` vs `diff`).
- **Test** genes are predicted and scored **once**, at the end, for all three methods.
- Scoring reuses Andrew's Norman setup (`stack_robustness.evaluation.EvalContext`): wMSE, Pearson Δ
  vs control and vs the mean baseline (including on the top-100 DE genes), DE PR-AUC, direction
  agreement, top-k overlap, gap closed relative to `control_baseline` and `mean_baseline`.
- The knocked-down gene itself is reported both ways: with it, and without it (requires a
  per-perturbation exclusion, since `EvalContext` panels are global gene lists).
- The X-Atlas `EvalContext` (truth, DE tables, baselines) is being built by a teammate; nothing is
  scored yet.

## 6. Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `common.sh` | Shared environment and data options (`--hgnc`, caps, local data path) |
| `make_panel.py` | Builds the 14,955-gene panel, alias list and summary |
| `plan_check.sh` | Full-scale `--plan-only` check (counts, no data read, no GPU) |
| `run_zeroshot.sh <gpu>` | A: predict validation genes with released STACK |
| `run_finetune.sh <gpu>` | C: 40k-step LoRA fine-tune, then predict validation genes (best and last adapters) |
| `mlp_features.py` | B: embeddings, targets and query profile for one stage |
| `mlp_train.py` | B: MLP grid, selection on validation, prediction files |
| `run_mlp.sh <gpu> [out] [subset flags]` | B: features for train/val/test in parallel, then the MLP |

The scripts call the team's code (`stack_cellline` on branch `stephen` @ `7bfb8d0`, and Andrew's
`stack_ttt` / `stack_robustness`), which is not included here. Scripts are deliberately without comments.
The data directory in `common.sh` is read from the `XATLAS_DATA` environment variable.

## 7. Run status (2026-12-06, UTC)

| Method | Status |
|---|---|
| A. Zero-shot | Done 06:35: 1,887 validation genes, `raw` + `diff`; 1 h 34 min (≈53 min loading, 1.26 s/gene), 48 GB RAM, 2.3 GB GPU |
| C. LoRA 40k | Running (data loading, then training, then validation prediction) |
| B. MLP | Running (features for train/val/test, then the grid) |

Full-scale plan: 8,805 train genes, 3.78 M perturbed cells (2.02 M HEK293T, 1.76 M HCT116); validation
stage 1,887 genes, 424,414 input cells, 0 truth cells loaded for prediction.
