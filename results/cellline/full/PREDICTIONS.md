# Study 1 predictions (Box)

The prediction files are too large for GitHub (37–203 MB each, 799 MB in total), so they are on Box:

**Box folder:** https://ucsf.box.com/s/skmyr9ahazo4zj2y9nsmg5pjlcbnzmf6

Folder layout: `val/` (1,887 validation perturbations), `test/` (1,887 held-out test perturbations), and
`truth/` (the observed profiles and DE results the predictions were scored against).
Each file is exactly the file that was scored (byte-identical to the run outputs; check with the checksums below).

| File | Model | Size (MB) | sha256 |
|---|---|---|---|
| `val/zeroshot.npz` | zero-shot STACK | 118.2 | `47136eb35501bf41da5a04d139c33b99306b133865b83f88dbc401e1bbc05779` |
| `val/lora_10k.npz` | STACK + LoRA, step 10,000 | 37.3 | `0b03ceed1e95d81c786434d7d74060ef18536cc6ef5d744daf796fba4d332ddc` |
| `val/lora_40k.npz` | STACK + LoRA, step 40,000 | 41.4 | `19d7fc14458b8ec25ea85a865d3b351544aa57173f133773d990d0c6064e67f3` |
| `val/mlp.npz` | frozen STACK + MLP | 203.2 | `360dbeee580fe843ca1cfefe5a9efa5ef05d74571017aa8b576090144f7a3e6d` |
| `test/zeroshot.npz` | zero-shot STACK | 116.8 | `58eba238c3d0bc479398963e6402b1f8ba2a85dcd6a27fc857c86b511e2b7fd3` |
| `test/lora_10k.npz` | STACK + LoRA, step 10,000 (not used in the comparison) | 37.1 | `06df868c2d65f9286733112f79b3cf56eaf3ff6676818bf33e8ca4ca6ca9eeeb` |
| `test/lora_40k.npz` | STACK + LoRA, step 40,000 (chosen on validation) | 41.2 | `8f4e068433671cded85d88ecb3d1b0534d92447cb4ada2d570d511112020d45d` |
| `test/mlp.npz` | frozen STACK + MLP (test winner) | 203.2 | `67de96a2dcacbc5434bc549fa8f1c207d1a92ee14bc9a4d6e614df3934628f58` |

Run-output names: `zeroshot/predict_val/predictions_frozen.npz`, `lora_40k/predict_val/predictions_{best,last}.npz`,
`mlp/predictions_mlp_{val,test}.npz`, `test_predictions/predictions_{frozen,lora_10k,lora_40k}.npz`.

## Format (`stack-cellline-predictions/1`)

| Key | Shape | Meaning |
|---|---|---|
| `genes` | (1887,) | knocked-down gene of each row (perturbation) |
| `panel` | (15012,) STACK, (14955,) MLP | readout genes (columns) |
| `diff` | (1887, panel) | scored profile: observed query profile + generated(prompt) − generated(control prompt) for STACK; query profile + predicted change for the MLP |
| `raw` | (1887, panel) | STACK: mean of the generated cells (reported as a check); MLP: same as `diff` |
| `query` | (panel,) | observed profile of the 384 HCT116 query cells (same cells for every model) |
| `query_rows` | (384,) | row indices of those cells in the stage's loaded cells |
| `control` | (panel,) | STACK only: generated profile from the control prompt |
| `settings`, `format` | JSON string | run settings (seeds, draws, stage) |

All profiles are mean log1p(counts / total_counts × 10⁴), with total_counts over all X-Atlas genes.
Scoring uses the 14,955 measured genes (`xatlas_measured_hgnc.txt`); the STACK files also hold the
57 unmeasured vocabulary genes, which are never scored.

```python
import numpy as np, pandas as pd
z = np.load("test/mlp.npz", allow_pickle=False)
pred = pd.DataFrame(z["diff"], index=z["genes"], columns=z["panel"])
change = pred - pd.Series(z["query"], index=z["panel"])
```

## Truth bundles (`truth/`, format `stack-cellline-truth/1`)

What the predictions were scored against, for gene-level figures (predicted vs true change, DE heatmaps,
knocked-down gene). Exported from the scorer's own context (`scripts/export_truth.py`); recomputing
the MLP's test Pearson Δ from these files gives the official values (0.0139 all, 0.1316 ≥10 DE).

| File | Size (MB) | sha256 |
|---|---|---|
| `truth/truth_val.npz` | 390.8 | `dc8af9fcbafd49ba8940586346373b13fab698fa9a21d4058975eedc3b3dfbc2` |
| `truth/truth_test.npz` | 390.7 | `a61fd20a2db67f82149933dcce29399ef3c0bde2087ea1b88c681d5094a6d339` |

| Key | Shape | Meaning |
|---|---|---|
| `perturbations` | (1887,) | knocked-down gene of each row (same set as the prediction files) |
| `genes` | (14955,) | scored panel (measured genes) |
| `truth` | (1887, 14955) | mean profile of each perturbation's HCT116 cells (≤256 cells) |
| `n_truth_cells` | (1887,) | cells behind each truth profile (median ≈202) |
| `control_pool` | (14955,) | stage's HCT116 control pool (2,000 cells); **true change = truth − control_pool** |
| `query` | (14955,) | the 384 query cells every model started from; **predicted change = diff − query** |
| `mean_training_change` | (14955,) | mean baseline's change (mean over training perturbations) |
| `de_ctrl_score`, `de_ctrl_pval`, `de_ctrl_pval_adj` | (1887, 14955) | Wilcoxon vs control pool, BH within perturbation; DE gene = `pval_adj < 0.05` |
| `de_rest_score`, `de_rest_pval_adj` | (1887, 14955) | t-test vs all other perturbed cells (wMSE weights, top-100 genes) |
| `settings` | JSON string | definitions above |

```python
import numpy as np, pandas as pd
t = np.load("truth/truth_test.npz", allow_pickle=False)
p = np.load("test/mlp.npz", allow_pickle=False)
genes, perts = list(t["genes"]), list(t["perturbations"])
true_change = pd.DataFrame(t["truth"] - t["control_pool"], index=perts, columns=genes)
pred = pd.DataFrame(p["diff"], index=p["genes"], columns=p["panel"]).loc[perts, genes]
pred_change = pred - pd.Series(p["query"], index=p["panel"])[genes]
de_genes = pd.DataFrame(t["de_ctrl_pval_adj"] < 0.05, index=perts, columns=genes)
```

Cell-level data (real and generated cells, validation only, 10–33 GB per file) is not shared; it stays on GPU2.

Scores: `eval/score_test/` and `eval/score_val/` (see `summary.md`).
