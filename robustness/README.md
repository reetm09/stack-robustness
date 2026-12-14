# Robustness to data quality

How STACK, TabPFN-3.5 and simple baselines degrade when the prompt or query cells become
sparse, technically corrupted, contaminated, or come from another plate, on one dataset:
OpenProblems PBMC donor 1 (Arc's `Stack-DrugPBMC-Example`, 32,530 cells, 14 drugs + DMSO,
2 plates). This folder reproduces the robustness results of the paper
("Robustness: Sensitivity to contextual information" and Appendix "Robustness settings and
additional results"). Every number and figure there comes from the files in
`results/robustness/pbmc_donor1/`.

Contents: [Setup](#setup) · [Full run](#full-run-gpu) ·
[Paper results](#reproducing-each-paper-result) · [Task and models](#task) ·
[Not covered](#not-covered-here-and-why)

## Setup

Robustness runs in a conda environment, not the `uv` environment of the other studies,
because it needs TabPFN-3.5 and `stack_ttt`. From the repo root:

```bash
bash scripts/setup_env.sh      # conda env `stack-robustness` from environment.yml, then the downloads below
python scripts/fetch_hf.py     # STACK, TabPFN-3.5 and the PBMC file into .cache/huggingface/ (also run by setup_env.sh)
```

| item | version used for the stored results |
|---|---|
| Python, torch | 3.12.16, 2.14.0+cu130 (RTX-class laptop GPU, 8 GB) |
| TabPFN | 10.2.0, `ModelVersion.V3_5` |
| STACK | `arcinstitute/Stack-Large-Aligned` (`bc_large_aligned.ckpt`), `arc-stack==0.1.3` (pulled in by `ttt/`) |
| data | `arcinstitute/Stack-DrugPBMC-Example`, `openproblems_donor1.h5ad` (CC-BY-4.0) |

`fetch_hf.py` links the files to `data/raw/stack/bc_large_aligned.ckpt`,
`data/raw/stack_vocab/basecount_1000per_15000max.pkl` and
`data/raw/arc_example/openproblems_donor1.h5ad`, the paths `run.py` reads. `data/` is git-ignored.
Everything is run from the repo root. CPU-only unit tests: `python -m pytest robustness/tests`.

## Full run (GPU)

```bash
python -m stack_quality.run --prompt-draws 10     # the stored results; resumes finished conditions if stopped
```

`--prompt-draws 10` gives the prompt-size arm 10 draws (the others keep the defaults in the
table below); without it that arm has 2 draws and Fig. 3b of the paper does not match.
A smoke test of the pipeline: `python -m stack_quality.run --only clean --limit-drugs 2 --tag pilot`
(writes to `results/robustness/pbmc_donor1_pilot/`, leaving the main results untouched).

Everything is seeded (`--seed 0`; cell orderings, corruption noise, STACK's generation seed,
TabPFN's `random_state`, bootstrap), but GPU kernels can change the last digits of STACK's
generated counts, so a rerun should match the stored scores closely, not bitwise.

Outputs, in `results/robustness/pbmc_donor1/`:

| file | content |
|---|---|
| `scores.csv.gz` | one row per condition × draw × target × model × panel × metric, with the DRF-style `gap_closed` |
| `baselines.csv.gz` | the fixed baselines and `pca_ceiling`, scored once |
| `timing.csv` | seconds per STACK call |
| `summary.md` | clean scores (mean and median) and per-arm degradation tables |
| `config.json` | every setting, the condition list and package versions |
| `figures/` | written by the notebook |

Cached scoring contexts and raw predictions per condition and draw go to
`data/processed/robustness/pbmc_donor1/` (git-ignored).

## Reproducing each paper result

All scores are Pearson Δctrl on the 2,000-gene hvg panel unless stated. A target is a
(drug, query cell type, plate); each target's score is first averaged over its draws, and
intervals are 95% bootstrap intervals over the 14 drugs.

### Design: targets, inputs and settings (Section "Robustness: Sensitivity to contextual information", Appendix `app:robust`)

- The 31 targets and the truth/duplicate split (seed 0): `pbmc.py` (`prepare`). The target ids
  (`drug|cell type|plate`) are the `perturbation` column of `scores.csv.gz`.
- The corruptions (binomial thinning, ambient RNA, irrelevant prompts) and every setting run
  (Table `tab:robust_settings`): `corrupt.py`, `conditions.py` and the `conditions` list in `config.json`.
- Check: `python -m pytest robustness/tests` runs unit tests of the conditions, corruptions,
  PBMC helpers, tabular models and scoring on synthetic data.

### Clean accuracy ("STACK is most accurate on clean inputs by correlation, not by error"; Fig. 3a, Table `tab:robust`)

- Source: the `clean` condition in `scores.csv.gz`, plus `baselines.csv.gz` for the duplicate
  and mean baselines. `summary.md` section "Clean condition, panel `hvg2000`" has the tables.
  (Paper Table 14, `tab:robust`.)
- Check against the paper: mean Pearson Δctrl STACK 0.419 (paper 0.42 [0.34, 0.50]), TabPFN
  0.371, copy of the T-cell effect 0.362, technical duplicate 0.723; median wMSE copy 0.045,
  TabPFN 0.050, STACK 0.053.
- Figure: `robustness_figure.ipynb`, panel (a) of `robustness_compact` and of `robustness`.

### Prompt quantity, relevance and count noise ("Prompt quantity and relevance matter; count noise does not"; Fig. 3b,c, Fig. `robust_full`, Table `tab:robust`)

- Source: the arms `prompt_size`, `thinning`, `ambient` and `contamination` in
  `scores.csv.gz`; the change from each model's clean score is taken per target, then averaged.
  `summary.md` has the per-arm degradation tables for the thinning, ambient and contamination
  arms; the prompt-size numbers (16 to 128 cells) are computed in the notebook (last code cell).
- Check against the paper (STACK): thinning prompt and query by 50%, −0.013; 20% ambient
  RNA in the prompt, −0.027; half the prompt from other drugs, −0.104 [0.008, 0.243]; 16
  prompt cells, −0.15 [0.12, 0.18].
- Figures: in `robustness_figure.ipynb`, the 5-panel cell writes `robustness.{pdf,png}` (Fig. 12 of the
  paper, `robust_full`), the compact cell writes `robustness_compact.{pdf,png}` (Fig. 3, `robust`), and the
  last cell prints the numbers of Table 14 (`tab:robust`).

### STACK versus the baselines ("STACK is not more robust than the baselines")

- Not a separate computation: it reads the same paired degradations for `stack`, `tabpfn`,
  `ridge`, `knn` and `source_effect_copy` in the figure and table above.
- The baselines: `tabular.py` (TabPFN, ridge, k-NN: prompt effect to query effect in a 50-PC
  space, leave-one-drug-out, one regressor per PC for TabPFN) and `stack_run.py` (STACK and
  the copy baseline). See "Models" below; the tabular models are fit on the other 13 drugs'
  measured effects and see no drug label.
- Plate swap (Belinostat, Dabrafenib; `plate` arm, `Gamma_plate` in `summary.md`) is run and stored
  but is not a main result of the paper.

## Task

Proposal Eq. 1, per target = (drug, query cell type, plate):

- **prompt** drug-treated T/NK cells, **control prompt** DMSO T/NK cells, **query** DMSO B and
  myeloid cells, all from the target's plate (12 drugs are on one plate only);
- **truth** the target's drug-treated B or myeloid cells, first random half; the second half is
  the technical duplicate. Truth is never corrupted.
- 31 targets with at least 30 cells. B and myeloid cells are scored separately: each drug's
  B/myeloid mix differs from DMSO's, which would otherwise read as a drug effect.

Default sizes fill STACK's window exactly (T = 1: 333 prompt + 179 query cells per 512-cell
window): up to 666 prompt cells and 179 query cells per cell type (2 windows per call).

### Models

| model | what it is |
|---|---|
| `stack` | frozen Stack-Large-Aligned, T = 1; generated(drug prompt) − generated(DMSO prompt), same query and seed |
| `stack_raw` | generated(drug prompt) − observed query |
| `tabpfn`, `ridge`, `knn` | prompt effect → query effect in a 50-PC space (PCA of DMSO cells, 2,000 HVGs), leave-one-drug-out, one pseudobulk row per target; TabPFN one regressor per PC |
| `source_effect_copy` | the prompt's T/NK effect copied onto the query |
| baselines | control, leave-one-drug-out mean, technical and interpolated duplicate; `pca_ceiling` = truth projected on the 50 PCs |

All predictions are an effect added to the target group's clean DMSO profile and scored with the
shared `stack_robustness` metrics. Tabular models are scored on the hvg panel only.

### Conditions (`conditions.py`)

| arm | settings | draws |
|---|---|---|
| clean | defaults | 3 |
| prompt size | 16, 32, 64, 128 cells (drug and DMSO prompt) | 10 (`--prompt-draws 10`) |
| query size | 16, 32, 64, 128 cells per cell type | 2 |
| thinning | ρ = 10, 25, 50% × prompt / query / both | 2 |
| ambient | α = 10, 20% × prompt / query (b = pooled count profile) | 2 |
| contamination | 10, 25, 50% of the drug prompt replaced by other drugs' T/NK cells | 2 |
| plate | prompt from the query's plate vs the other plate (Belinostat, Dabrafenib) | 5 |

Draws are paired: every condition starts from the same cell orderings, and smaller sets are
prefixes of larger ones, so differences between conditions are not sampling noise.

## Not covered here (and why)

- Donor and study holdouts, donor covariates (KPMP, Wells): one donor. Plate stands in for a
  covariate, on two drugs.
- Library-size scaling, doublets, gene amplification; STACK adaptation levels beyond zero-shot;
  scVI and the doubly robust estimator.
- Tabular-model randomness: one pseudobulk per training target and one truth/duplicate split.
  Repeated subsampled pseudobulks (as replicates and extra context rows, keeping a held-out
  drug's replicates out of its own context) and repeated splits are left for the full report.
  With 13 training drugs per held-out drug, the tabular models are data-starved here.
- Prompts below 333 cells are repeated inside STACK's window, so the prompt-size arm measures a
  small prompt repeated, not fewer prompt slots.
