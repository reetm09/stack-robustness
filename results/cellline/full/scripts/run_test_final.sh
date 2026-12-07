#!/usr/bin/env bash
set -euo pipefail
STEP=${1:?LoRA step chosen on validation: 10k or 40k}
FLAG=${2:-}
case "$STEP" in 10k|40k) ;; *) echo "step must be 10k or 40k" >&2; exit 2 ;; esac
if [ "$FLAG" != "--final" ]; then
  echo "test is scored once, after the validation choices are fixed: pass --final" >&2
  exit 2
fi
source ~/CS282/scripts/common.sh
export CUDA_VISIBLE_DEVICES=
F=results/cellline/full
E=$F/eval
T=$F/test_predictions
OUT=$E/score_test
if [ -e "$OUT" ]; then
  echo "$OUT exists: test has already been scored" >&2
  exit 1
fi
for f in "$T/predictions_frozen.npz" "$T/predictions_lora_$STEP.npz" "$F/mlp/predictions_mlp_test.npz" "$F/mlp/features_train.npz"; do
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done
mkdir -p "$E"
printf '{"lora_step": "%s", "chosen_on": "validation", "decided": "%s"}\n' "$STEP" "$(date -u +%FT%TZ)" > "$E/test_choice.json"
if [ ! -s "$E/eval_test.npz" ]; then
  echo "== build eval test $(date)"
  /usr/bin/time -v -o "$E/time_eval_test.txt" \
    python ~/CS282/scripts/eval_build.py "${DATA[@]}" "${CAPS[@]}" --stage test --final \
      --panel ~/CS282/data/panels/xatlas_measured_hgnc.txt \
      --train-features "$F/mlp/features_train.npz" --out "$E" > "$E/eval_test.log" 2>&1
  tail -1 "$E/eval_test.log"
fi
echo "== score test $(date)"
/usr/bin/time -v -o "$E/time_score_test.txt" \
  python ~/CS282/scripts/eval_score.py --context "$E/eval_test.npz" --reference "$E/reference_test.npz" \
    --train-features "$F/mlp/features_train.npz" --compare zeroshot lora mlp --workers 9 --out "$OUT" \
    --model zeroshot="$T/predictions_frozen.npz" lora="$T/predictions_lora_$STEP.npz" \
      mlp="$F/mlp/predictions_mlp_test.npz" \
      zeroshot_raw="$T/predictions_frozen.npz:raw" lora_raw="$T/predictions_lora_$STEP.npz:raw" \
    > "$E/score_test.log" 2>&1
echo "== done $(date)"
