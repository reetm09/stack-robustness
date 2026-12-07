# Study 1 full runs: X-Atlas/Orion HEK293T → HCT116 (2026-12-06)

Three adaptation strategies, run on GPU2 on the 70/15/15 gene split (8,805 / 1,887 / 1,887 genes),
`--hgnc`, ≤256 cells per gene and line, ≤2,000 controls per pool. Methods: `METHODS.md`. Scripts: `scripts/`.

## Result (test scored once, 2026-12-07)

**Winner: frozen STACK + MLP**, first by the Stack rule (most first places on Stack's five core metrics:
Pearson Δ, DE Spearman LFC, PR-AUC, DE overlap, Spearman effect size) in all four views
(with / without the knocked-down gene × all 1,887 / ≥10 true DE genes). LoRA step 40,000 was chosen on
validation (first in all four validation views vs step 10,000).

Test, perturbations with ≥10 true DE genes (114), median per perturbation:

| | Zero-shot STACK | STACK + LoRA 40k | Frozen STACK + MLP | Mean baseline |
|---|---|---|---|---|
| Pearson Δ | 0.008 | 0.055 | **0.132** | 0.010 |
| DE Spearman LFC | 0.000 | 0.168 | **0.315** | 0.038 |
| PR-AUC | **0.035** | 0.028 | 0.021 | 0.011 |
| DE overlap (N = true DE) | **0.069** | 0.062 | 0.056 | 0.007 |
| Spearman effect size | 0.471 | 0.362 | **0.604** | — |
| Pearson Δ, top-100 DE (Andrew) | 0.013 | 0.124 | **0.271** | 0.047 |
| First places (4 views) | 1 / 2 / 2 / 2 | 2 / 0 / 2 / 0 | **4 / 3 / 3 / 3** | |

- Low absolute values reflect the data: 56% of validation perturbations have no DE genes, and a split-half
  of the real cells gives only 0.07 (all) / 0.34 (≥10 DE) / 0.57 (≥50 DE) Pearson Δ (`eval/diagnose_val.json`).
- Scoring: interim X-Atlas scorer from Andrew's code (`scripts/eval_build.py`, `eval_score.py`); truth change
  vs the stage's 2,000-cell control pool, each prediction's change vs its 384 query cells, mean baseline =
  mean training change. All of Andrew's metrics: `eval/score_test/andrew_metrics_with_target.json`.
- Supplementary cell-eval 0.6.6 (validation, zero-shot vs LoRA 40k, `celleval_val/`): LoRA better on
  Pearson Δ (0.020 vs 0.010) and MSE (0.006 vs 0.026); DE-based metrics uninformative (no significant DE
  genes in either model's generated cells).

Prediction files are on Box (link and checksums in `PREDICTIONS.md`). Adapter / MLP weights are not in this upload.

## A. Zero-shot (`zeroshot/`)

| | |
|---|---|
| Predicted | 1,887 validation genes × 15,012 genes, `raw` + `diff` |
| Wall clock | 1 h 34 min (≈53 min loading, 40 min predicting = 1.26 s/gene) |
| Peak RAM / GPU | 48 GB / 2.3 GB |

## C. STACK + LoRA, 40,000 steps (`lora_40k/`)

Validation loss on 200 fixed validation genes (`val_curve.jsonl`), every 2,000 steps:

| step | total loss | energy distance | reconstruction | sliced W. | f_CLS (frozen) |
|---|---|---|---|---|---|
| 0 (zero-shot) | 13.77 | 12.03 | 0.884 | 0.053 | 0.850 |
| 2,000 | 4.94 | 3.18 | 0.756 | 0.052 | 1.000 |
| 10,000 | **4.56** | 2.96 | 0.727 | 0.065 | 0.878 |
| 20,000 | 4.85 | 2.90 | 0.724 | 0.086 | 1.220 |
| 40,000 | 4.77 | **2.77** | 0.723 | 0.096 | 1.283 |

- `best_step` = 10,000 (lowest **total** loss). Energy distance, the cell-line transfer term, keeps
  falling to step 40,000. The difference comes from the f_CLS term, which is frozen (`--freeze-cls`) and
  so cannot be trained, yet changes as the embeddings move. **Selecting by total loss is therefore
  driven partly by an untrained term.** Both adapters were used for prediction: `best` (10k) and
  `last` (40k). Choose between them with the scorer on validation genes.
- Training: 6 h 33 min wall clock (data loading ≈2 h; 40k steps ≈3.6 h at 0.32 s/step; validation
  checks 42 min). Peak RAM 484 GB; peak GPU 3.4 GB.
- Validation prediction (1,887 genes, arms `best` and `last`): 1 h 55 min, ≈40 min per arm.

## B. Frozen STACK + MLP (`mlp/`)

- Selected (lowest validation MSE of the HCT116 change, 14,955 genes): width 256, depth 2,
  dropout 0.5, weight decay 1.0, best epoch 33. Grid of 36 settings in 4.3 min.

| Validation MSE of the change (1,887 genes × 14,955 genes) | |
|---|---|
| Zero change (predict the controls) | **0.000393** |
| MLP (selected) | 0.000407 |
| Mean training effect | 0.000417 |

- On whole-panel MSE the MLP does **not** beat predicting no change; all 36 settings lie between
  0.000407 and 0.000420. Whole-panel MSE is dominated by genes that do not respond, so this is not the
  final word: the scorer's DE-based metrics (top-100 DE genes, DE PR-AUC, direction) are needed.
- Wall clock 2 h 20 min, almost all data loading (three stages in parallel).
