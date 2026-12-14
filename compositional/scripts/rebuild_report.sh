#!/bin/bash
# Rebuild Experiment 2 tables + report figures; log to results/compositional/logs/report_rebuild.log
cd "$(dirname "$0")/../.." || exit 1
source ~/.local/share/miniconda3/etc/profile.d/conda.sh && conda activate stack-comp
LOG=results/compositional/logs/report_rebuild.log
{
  echo "=== start $(date)"
  for s in make_table plot_report plot_main plot_extra plot_poster; do
    echo "--- $s $(date +%T)"; python compositional/scripts/$s.py 2>&1 | grep -v -i "warning\|inplace" || echo "FAILED: $s"
  done
  echo "--- tests $(date +%T)"; (cd compositional && python -m pytest -q tests 2>&1 | tail -2)
  echo "=== DONE $(date)"
} > "$LOG" 2>&1
