#!/bin/bash
# Gate every new net of run1 (newest first, at most one gate at a time): 40 games against our MCTS on 32x32.
cd ~/lab-iacd-data/az
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
mkdir -p run1/gates run1/nets
while true; do
  rsync -a desktop:lab-iacd-data/az/run1/nets/ run1/nets/ 2>/dev/null
  v=$(ls run1/nets | sort | tail -n 1); v=${v%.pt}
  if [ -n "$v" ] && [ ! -e run1/gates/$v.json ] && [ ! -e run1/gates/$v.running ]; then
    touch run1/gates/$v.running
    AZ_NET=run1/nets/$v.pt AZ_SIMS=64 "$PY" gate.py run1/gates/$v.json --games 40 --seed 7000000 2>&1 | grep -v Warn > run1/gates/$v.log
    rm -f run1/gates/$v.running
  fi
  sleep 60
done
