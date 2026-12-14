# Cross-cell-line transfer (Context experiment)

Predicts how a CRISPRi knockdown changes HCT116 cells from the same knockdown in HEK293T cells,
for genes never seen in training (X-Atlas/Orion). Three models are compared on one gene split and
one scorer:

- **Zero-shot STACK:** the released Stack-Large-Aligned checkpoint, prompted with HEK293T knockdown
  cells and queried with HCT116 control cells.
- **STACK + LoRA:** global fine-tuning of LoRA adapters (rank 8, alpha 16) on cross-cell attention
  in all layers and the decoder, with STACK's post-training loss. It is selected on validation.
- **Frozen STACK + MLP:** an MLP on frozen STACK effect embeddings, trained with MSE on each gene's
  mean change in HCT116.

The package reuses `stack_ttt` (`../ttt`) and `stack_robustness` (`..`) unchanged.

## Layout

| Path | Contents |
|---|---|
| `src/stack_cellline/` | split builder, X-Atlas loader, training tasks, LoRA fine-tuning, prediction |
| `tests/` | unit tests (synthetic data, tiny STACK, CPU) |
| `splits/xatlas_orion/` | the gene and control split used by every model |
| `scripts/` | the run, MLP, scoring and cell-eval scripts of the full study |
| `../results/cellline/full/` | final scores, rankings, training curves and settings |

## Install and test

```bash
cd cellline
uv sync
uv run pytest
```

## Inputs

The scripts read their inputs from `DATA_DIR` (default `data/` at the repository root) and the
X-Atlas/Orion count files from `XATLAS_DATA`:

| File under `DATA_DIR` | Source |
|---|---|
| `raw/stack/bc_large_aligned.ckpt`, `raw/stack/basecount_1000per_15000max.pkl` | `arcinstitute/Stack-Large-Aligned` (Hugging Face) |
| `xatlas_orion_obs/{HEK293T,HCT116}_obs.parquet` | `python cellline/scripts/fetch_xatlas_obs.py <DATA_DIR>/xatlas_orion_obs` |
| `xatlas_orion_meta/metadata/gene_metadata.parquet` | `Xaira-Therapeutics/X-Atlas-Orion` (Hugging Face) |
| `raw/hgnc/hgnc_complete_set.txt` | HGNC complete set (renames 255 X-Atlas genes to STACK's symbols) |
| `panels/xatlas_measured_hgnc.txt` | built by `make_panel.py` (below): the 14,955 measured vocabulary genes |

## Reproduce the study

Run from the repository root with `DATA_DIR` and `XATLAS_DATA` set. Each GPU step takes the GPU
index as its first argument. Outputs go to `results/cellline/full/`.

```bash
# 0. The split is committed. To rebuild it (identical files):
PYTHONPATH=cellline/src python -m stack_cellline.split \
    --obs HEK293T=$DATA_DIR/xatlas_orion_obs/HEK293T_obs.parquet HCT116=$DATA_DIR/xatlas_orion_obs/HCT116_obs.parquet \
    --gene-col gene_target --batch-col sample --cell-id-col cell_barcode --guide-col guide_target \
    --control-label Non-Targeting --lines HEK293T HCT116 --out cellline/splits/xatlas_orion --overwrite

# 1. Scored gene panel, and a full-scale plan without loading data
python cellline/scripts/make_panel.py --vocab $DATA_DIR/raw/stack/basecount_1000per_15000max.pkl \
    --gene-metadata $DATA_DIR/xatlas_orion_meta/metadata/gene_metadata.parquet \
    --hgnc $DATA_DIR/raw/hgnc/hgnc_complete_set.txt --out $DATA_DIR/panels/xatlas_measured_hgnc.txt
bash cellline/scripts/plan_check.sh

# 2. Models: zero-shot, LoRA (40,000 steps, then validation predictions at steps 10k and 40k), MLP
bash cellline/scripts/run_zeroshot.sh 0
bash cellline/scripts/run_finetune.sh 0
bash cellline/scripts/run_mlp.sh 0 results/cellline/full/mlp

# 3. Validation: scorer, then the LoRA step choice (Stack rule, lora_10k vs lora_40k)
bash cellline/scripts/run_eval_build.sh val
F=results/cellline/full
PYTHONPATH=cellline/src:src:ttt/src python cellline/scripts/eval_score.py \
    --context $F/eval/eval_val.npz --reference $F/eval/reference_val.npz \
    --train-features $F/mlp/features_train.npz --compare lora_10k lora_40k --out $F/eval/score_val \
    --model zeroshot=$F/zeroshot/predict_val/predictions_frozen.npz \
            lora_10k=$F/lora_40k/predict_val/predictions_best.npz \
            lora_40k=$F/lora_40k/predict_val/predictions_last.npz \
            mlp=$F/mlp/predictions_mlp_val.npz \
            zeroshot_raw=$F/zeroshot/predict_val/predictions_frozen.npz:raw \
            lora_10k_raw=$F/lora_40k/predict_val/predictions_best.npz:raw \
            lora_40k_raw=$F/lora_40k/predict_val/predictions_last.npz:raw

# 4. Test: predict every model, then score once with the step chosen on validation
bash cellline/scripts/run_predict_test.sh 0
bash cellline/scripts/run_mlp_test.sh 0 results/cellline/full/mlp
bash cellline/scripts/run_test_final.sh 40k --final

# 5. Supplementary cell-eval on generated cells (validation; an environment with cell-eval 0.6.6
#    and pdex 0.1.28, its python in CELLEVAL_PY; working files in CELLEVAL_DIR).
#    Generate cells (frozen first: it also writes the real cells), then DE in 12 shards, then compare.
bash cellline/scripts/run_celleval_val.sh 0 frozen
bash cellline/scripts/run_celleval_val.sh 0 lora_40k
bash cellline/scripts/run_celleval_fast.sh frozen
bash cellline/scripts/run_celleval_fast.sh lora_40k
python cellline/scripts/celleval_compare.py --dir $CELLEVAL_DIR/val --models frozen lora_40k \
    --out results/cellline/full/celleval_val/celleval_compare_val.json
```

`run_celleval_fast.sh` reads the real cells' DE from `$CELLEVAL_DIR/val/real_de.csv`. That file
comes from the same shard and merge scripts (`celleval_shard_de.py`, `celleval_merge_de.py`) run
on `real_val.h5ad`, but that command was not saved in a script.

Step 3's command is the one recorded in `results/cellline/full/eval/score_val/report.json`. The
test set is scored once: `run_test_final.sh` refuses to run without `--final` or a second time,
and writes the validation choice to `eval/test_choice.json` before scoring.

Other scripts:

- `export_truth.py`: the scorer's truth profiles and DE calls.
- `diagnose_val.py`: the split-half noise ceiling.
- `andrew_metrics.py`: the shared scorer's full metric table.
- `celleval_compare.py`: the cell-eval comparison table.
- `package_model.py`: packages the selected model.

## Results (`results/cellline/full/`)

| Path | Contents |
|---|---|
| `eval/score_test/` | test scores per perturbation, medians and rankings in four views (with/without the knocked-down gene; all perturbations or those with at least 10 true DE genes) |
| `eval/score_val/` | the same for validation, with LoRA steps 10k and 40k |
| `eval/test_choice.json` | the LoRA step chosen on validation, written before the test run |
| `eval/diagnose_val.json` | split-half noise ceiling and knocked-down-gene checks (validation) |
| `eval/eval_{val,test}.json` | scorer settings (panel, control pool, DE tests) |
| `lora_40k/` | training loss per step (`history.jsonl`), validation curve (`val_curve.jsonl`), settings (`run.json`) |
| `mlp/mlp_summary.json` | MLP grid, selected setting and validation MSE |
| `zeroshot/`, `lora_40k/predict_val/` | prediction settings and seeds (`predict.json`) |
| `celleval_val/` | supplementary cell-eval results (validation, zero-shot vs LoRA) |

Test, 114 perturbations with at least 10 true DE genes, median Pearson delta: zero-shot 0.008,
LoRA 0.055, MLP 0.132.

## Prediction files

The prediction and truth files (37 to 391 MB each) are on Box:
https://ucsf.box.com/s/skmyr9ahazo4zj2y9nsmg5pjlcbnzmf6. The folders are `val/` and `test/` (one
`.npz` per model) and `truth/`.

| File | sha256 |
|---|---|
| `val/zeroshot.npz` | `47136eb35501bf41da5a04d139c33b99306b133865b83f88dbc401e1bbc05779` |
| `val/lora_10k.npz` | `0b03ceed1e95d81c786434d7d74060ef18536cc6ef5d744daf796fba4d332ddc` |
| `val/lora_40k.npz` | `19d7fc14458b8ec25ea85a865d3b351544aa57173f133773d990d0c6064e67f3` |
| `val/mlp.npz` | `360dbeee580fe843ca1cfefe5a9efa5ef05d74571017aa8b576090144f7a3e6d` |
| `test/zeroshot.npz` | `58eba238c3d0bc479398963e6402b1f8ba2a85dcd6a27fc857c86b511e2b7fd3` |
| `test/lora_10k.npz` | `06df868c2d65f9286733112f79b3cf56eaf3ff6676818bf33e8ca4ca6ca9eeeb` |
| `test/lora_40k.npz` | `8f4e068433671cded85d88ecb3d1b0534d92447cb4ada2d570d511112020d45d` |
| `test/mlp.npz` | `67de96a2dcacbc5434bc549fa8f1c207d1a92ee14bc9a4d6e614df3934628f58` |
| `truth/truth_val.npz` | `dc8af9fcbafd49ba8940586346373b13fab698fa9a21d4058975eedc3b3dfbc2` |
| `truth/truth_test.npz` | `a61fd20a2db67f82149933dcce29399ef3c0bde2087ea1b88c681d5094a6d339` |

Each prediction file holds:

- `genes`: the knocked-down gene of each row;
- `panel`: the readout genes;
- `diff`: the scored profile;
- `raw`: for STACK, the mean of the generated cells;
- `query`: the 384 HCT116 query cells' profile.

Profiles are mean log1p(counts / total_counts x 10^4), with `total_counts` over all X-Atlas genes.
