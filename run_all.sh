#!/bin/bash
# Overnight run: 5 seeds x {iid, burst} for the proposed system, the baselines and the ablation,
# with the makam pitch-histogram check, then the real UDP socket test and the statistics.
# Start with:   caffeinate -i bash run_all.sh
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p results
LOG=results/run_all.log
echo "start $(date)" | tee $LOG
for SEED in 0 1 2 3 4; do
  for MODE in "" "--burst"; do
    echo "== seed $SEED $MODE  $(date +%H:%M)" | tee -a $LOG
    $PY evaluate_conceal.py --run runs/conceal --n 200 --seed $SEED --pitch $MODE 2>&1 | tail -3 | tee -a $LOG || echo "FAILED conceal $SEED $MODE" | tee -a $LOG
    $PY baselines.py --n 200 --seed $SEED --pitch $MODE 2>&1 | tail -3 | tee -a $LOG || echo "FAILED baselines $SEED $MODE" | tee -a $LOG
    $PY evaluate_semcom.py --run runs/dac64_ft --n 200 --seed $SEED --pitch $MODE 2>&1 | tail -3 | tee -a $LOG || echo "FAILED ablation $SEED $MODE" | tee -a $LOG
  done
done
echo "== socket test $(date +%H:%M)" | tee -a $LOG
$PY socket_test.py --run runs/conceal --n 20 2>&1 | tail -15 | tee -a $LOG
$PY socket_test.py --run runs/conceal --n 20 --burst 2>&1 | tail -15 | tee -a $LOG
echo "== statistics $(date +%H:%M)" | tee -a $LOG
$PY stats.py 2>&1 | tee -a $LOG
echo "done $(date)" | tee -a $LOG
