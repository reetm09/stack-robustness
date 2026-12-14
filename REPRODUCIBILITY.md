# Reproducibility

Each analysis has its own folder and its own README with the full instructions; this file says
where to start and what to check. All commands run from the repo root. Data and model
checkpoints are downloaded, not committed (`data/` is git-ignored), and every analysis stores the
results behind the paper under `results/`, so tables and figures can be rebuilt without a GPU.

- `src/stack_robustness/` is the scoring code shared by every analysis (`uv sync`, `uv run pytest`;
  see [`README.md`](README.md)).
- `ttt/` loads STACK and holds the LoRA, adaptation and generation code the analyses reuse.
- Environments: `uv` (one per folder: the root, `ttt/`, `compositional/`, `cellline/`) except
  robustness, which needs TabPFN and uses the conda environment in `environment.yml`.

## Combinatorial perturbations (Norman et al. 2019)

From [`compositional/REPORT.md`](compositional/REPORT.md), section "Reproduce": the results
tables and figures are rebuilt from the saved scores with

```bash
cd stack-robustness
python compositional/scripts/make_table.py      # LaTeX tables (+ EVALUATION.md) (fingerprint 649186ea852b)
python compositional/scripts/plot_report.py     # figures/report_*.png + results/compositional/report/*.csv
python compositional/scripts/plot_main.py       # figures/composition_main.png
python compositional/scripts/plot_extra.py      # figures/composition_halfsum.png (+ 2 more)
```

Environment and CPU tests: [`compositional/README.md`](compositional/README.md), "Setup".
The splits are in `splits/compositional/` ([`compositional/SPLITS.md`](compositional/SPLITS.md)).
The STACK runs and fine-tuning need a GPU: [`compositional/cluster/README.md`](compositional/cluster/README.md).

## Cross-cell-line transfer (HEK293T to HCT116, X-Atlas/Orion)

Zero-shot STACK, STACK with LoRA fine-tuning, and an MLP on frozen STACK embeddings, scored on one
gene split. The full commands are in [`cellline/README.md`](cellline/README.md), "Reproduce the study";
in outline:

- **Environment:** `cd cellline && uv sync && uv run pytest` (CPU, synthetic data).
- **Inputs**, under `DATA_DIR` (default `data/`; the X-Atlas/Orion count files under `XATLAS_DATA`):
  the STACK checkpoint and vocabulary (`arcinstitute/Stack-Large-Aligned`), the HEK293T and HCT116
  observation tables (`cellline/scripts/fetch_xatlas_obs.py`), the X-Atlas/Orion gene metadata and
  the HGNC complete set. The gene split is committed in `cellline/splits/xatlas_orion/`.
- **Run**, one GPU index per step: build the gene panel (`make_panel.py`, `plan_check.sh`); run
  zero-shot, fine-tuning (40,000 steps) and the MLP (`run_zeroshot.sh`, `run_finetune.sh`,
  `run_mlp.sh`); score validation and choose the LoRA step (`run_eval_build.sh val`,
  `eval_score.py`); predict and score the test set once (`run_predict_test.sh`, `run_mlp_test.sh`,
  `run_test_final.sh 40k --final`); optionally the supplementary cell-eval (`run_celleval_*.sh`).
- **Stored results:** `results/cellline/full/` (scores, rankings, training curves, settings). The
  prediction files are on Box with their sha256 listed in `cellline/README.md`.
- **Check:** test median Pearson Δ over the 114 perturbations with at least 10 true DE genes:
  zero-shot 0.008, LoRA 0.055, MLP 0.132 (from `cellline/README.md`).

## Robustness to data quality (OpenProblems PBMC)

Conda environment from `environment.yml` (`bash scripts/setup_env.sh`), then
`python -m stack_quality.run --prompt-draws 10` (GPU) for the full run, or the notebook
`robustness/scripts/robustness_figure.ipynb` to rebuild the figures from the stored scores in
`results/robustness/pbmc_donor1/` (CPU). [`robustness/README.md`](robustness/README.md) has one
section per paper result, with the files, commands and numbers to check.

## Test-time training and adaptation (Norman et al. 2019)

> **TODO (Andrew):** this section is a placeholder. The `ttt/` code and tests are on `main`; its
> README, protocol, scripts and results are on the `andrew` branch and not yet merged. When they
> are, fill in:
>
> - [ ] environment and CPU tests (`ttt/`), including the pinned `arc-stack` version
> - [ ] inputs: the Norman data file and STACK checkpoint (paths and where to download), and the
>       splits in `splits/norman2019_*.csv`
> - [ ] the commands in order: the shared adapter, validation runs, the one test run, scoring
> - [ ] seeds, GPU and approximate run time
> - [ ] where the stored results are (`results/ttt/...`) and which paper table or figure each
>       one backs, with two or three numbers to check
> - [ ] a link to `ttt/README.md` and `ttt/PROTOCOL.md`
