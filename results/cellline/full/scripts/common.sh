source ~/miniforge3/etc/profile.d/conda.sh
conda activate cs282
cd ~/CS282/stack-robustness
export PYTHONPATH=cellline/src:../andrew-code/src:../andrew-code/ttt/src
D=~/CS282/data
DATA=(--checkpoint "$D/raw/stack/bc_large_aligned.ckpt"
      --vocab "$D/raw/stack/basecount_1000per_15000max.pkl"
      --gene-metadata "$D/xatlas_orion_meta/metadata/gene_metadata.parquet"
      --obs HEK293T="$D/xatlas_orion_obs/HEK293T_obs.parquet" HCT116="$D/xatlas_orion_obs/HCT116_obs.parquet"
      --split cellline/splits/xatlas_orion
      --data "${XATLAS_DATA:?set XATLAS_DATA to the X-Atlas/Orion data directory}"
      --hgnc "$D/raw/hgnc/hgnc_complete_set.txt")
CAPS=(--max-cells-per-gene 256 --max-controls 2000)
