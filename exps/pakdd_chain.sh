#!/bin/bash
# PAKDD expansion chain: E1..E7 sequentially, one at a time, scoring after each.
# Launch detached: screen -dmS pakdd_chain bash exps/pakdd_chain.sh
# Monitor: tail -f logs/<exp>.log ; cat logs/chain_STATUS.txt
set -u
cd "$(dirname "$0")/.."
VENV="$HOME/agentbench-study/.venv/bin/python"
mkdir -p logs scores

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

run_phase() {
  exp=$1
  echo "=== $(stamp) START $exp ===" | tee -a logs/chain_STATUS.txt
  $VENV exps/pakdd.py --exp "$exp" > "logs/$exp.log" 2>&1
  rc=$?
  echo "=== $(stamp) END $exp rc=$rc ===" | tee -a logs/chain_STATUS.txt
  if [ $rc -ne 0 ]; then
    echo "CHAIN STOPPED at $exp rc=$rc (see logs/$exp.log)" | tee -a logs/chain_STATUS.txt
    exit $rc
  fi
  $VENV analysis/score.py "records_$exp.jsonl" > "scores/score_$exp.txt" 2>&1
  cp tables.json "tables_$exp.json"
  $VENV exps/pakdd_report.py "records_$exp.jsonl" > "scores/appendix_$exp.tsv" 2>&1
  echo "--- $exp score.py ---" | tee -a logs/chain_STATUS.txt
  cat "scores/score_$exp.txt" | tee -a logs/chain_STATUS.txt
  echo "--- $exp splits ---" | tee -a logs/chain_STATUS.txt
  grep "^## " "scores/appendix_$exp.tsv" | tee -a logs/chain_STATUS.txt
}

if [ $# -gt 0 ]; then
  EXPS="$*"
else
  EXPS="e1 e2 e3 e4 e5 e6 e7"
fi
echo "=== $(stamp) CHAIN START ($EXPS) ===" | tee -a logs/chain_STATUS.txt
for exp in $EXPS; do
  run_phase "$exp"
done
echo "=== $(stamp) CHAIN ALL DONE ===" | tee -a logs/chain_STATUS.txt
