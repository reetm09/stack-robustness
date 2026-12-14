# Shared settings for the cross-cell-line scripts (sourced by run_*.sh and plan_check.sh).
# DATA_DIR: where the inputs are (default: data/, layout in cellline/README.md).
# XATLAS_DATA: the X-Atlas/Orion count files.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=cellline/src:src:ttt/src${PYTHONPATH:+:$PYTHONPATH}
SCRIPTS=cellline/scripts
D=${DATA_DIR:-data}
PANEL=$D/panels/xatlas_measured_hgnc.txt
DATA=(--checkpoint "$D/raw/stack/bc_large_aligned.ckpt"
      --vocab "$D/raw/stack/basecount_1000per_15000max.pkl"
      --gene-metadata "$D/xatlas_orion_meta/metadata/gene_metadata.parquet"
      --obs HEK293T="$D/xatlas_orion_obs/HEK293T_obs.parquet" HCT116="$D/xatlas_orion_obs/HCT116_obs.parquet"
      --split cellline/splits/xatlas_orion
      --data "${XATLAS_DATA:?set XATLAS_DATA to the X-Atlas/Orion data directory}"
      --hgnc "$D/raw/hgnc/hgnc_complete_set.txt")
CAPS=(--max-cells-per-gene 256 --max-controls 2000)
