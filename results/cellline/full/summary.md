# Study 1 full runs: X-Atlas/Orion HEK293T → HCT116 (2026-12-06)

Three adaptation strategies, run on GPU2 on the 70/15/15 gene split (8,805 / 1,887 / 1,887 genes),
`--hgnc`, ≤256 cells per gene and line, ≤2,000 controls per pool. Methods: `METHODS.md`. Scripts: `scripts/`.

**Nothing is scored yet.** The X-Atlas `EvalContext` (Andrew's Norman setup: top-100 DE genes etc.) is
still to be built. Only validation genes were predicted with A and C; test genes are scored once, at the end.

Prediction files (`.npz`) and adapters / MLP weights (`.pt`) are not in this upload (5–477 MB each;
GitHub's web upload limit is 25 MB). They are on GPU2 under `~/CS282/stack-robustness/results/cellline/full/`.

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
