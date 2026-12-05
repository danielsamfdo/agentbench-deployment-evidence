#!/bin/bash
# Retry env-crash tasks: crash records were deleted, so each phase resumes
# everything done and runs only the missing tasks. Re-scores after each.
cd "$(dirname "$0")/.."
VENV="$HOME/agentbench-study/.venv/bin/python"
for exp in e1 e5 e6; do
  echo "=== RETRY $exp ==="
  $VENV exps/pakdd.py --exp "$exp"
  echo "pakdd_rc=$?"
  $VENV analysis/score.py "records_$exp.jsonl" > "scores/score_$exp.txt" 2>&1
  cp tables.json "tables_$exp.json"
  $VENV exps/pakdd_report.py "records_$exp.jsonl" > "scores/appendix_$exp.tsv" 2>&1
  grep "^## " "scores/appendix_$exp.tsv"
done
echo "RETRY ALL DONE"
