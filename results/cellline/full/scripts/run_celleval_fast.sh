#!/usr/bin/env bash
set -euo pipefail
NAME=${1:?frozen or lora_40k}
SHARDS=${2:-12}
WORKERS=${3:-3}
source ~/miniforge3/etc/profile.d/conda.sh
conda activate celleval
V=${CELLEVAL_DIR:?set CELLEVAL_DIR to the cell-eval working directory}/val
REAL_DE=$V/real_de.csv
S=$V/shards_$NAME
OUT=$V/celleval2_$NAME
mkdir -p $S
echo "== pred DE shards $NAME $(date)"
pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  [ -s $S/pred_$i.csv ] && continue
  python ~/CS282/scripts/celleval_shard_de.py --adata $V/pred_${NAME}_val.h5ad --shard $i --n-shards $SHARDS --workers $WORKERS --out $S/pred_$i.csv > $S/pred_$i.log 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait $pid || { echo "shard job $pid failed" >&2; exit 1; }; done
grep -h '^{' $S/pred_*.log
echo "== merge $(date)"
[ -s $V/pred_de_$NAME.csv ] || python ~/CS282/scripts/celleval_merge_de.py --shards $S/pred_*.csv --expect 1887 --out $V/pred_de_$NAME.csv
echo "== cell-eval metrics $(date)"
python ~/CS282/scripts/celleval_run.py --pred $V/pred_${NAME}_val.h5ad --real $V/real_val.h5ad --de-pred $V/pred_de_$NAME.csv --de-real $REAL_DE --out $OUT --threads 16 > $V/celleval2_$NAME.log 2>&1
grep '^{' $V/celleval2_$NAME.log
echo "== done $(date)"
