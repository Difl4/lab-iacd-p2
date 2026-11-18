#!/bin/bash
# Gate the run's current BEST net (the one self-play uses) against our MCTS whenever it changes: 40 games, 32x32.
cd ~/lab-iacd-data/az; RUN=${1:-run2}
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
mkdir -p $RUN/gates $RUN/nets
while true; do
  rsync -a desktop:lab-iacd-data/az/$RUN/nets/ $RUN/nets/ 2>/dev/null
  rsync -a desktop:lab-iacd-data/az/$RUN/best.json $RUN/best.json 2>/dev/null
  if [ -e $RUN/best.json ]; then
    v=$(printf "v%04d" $("$PY" -c "import json;print(json.load(open('$RUN/best.json'))['version'])"))
    if [ ! -e $RUN/gates/$v.json ] && [ ! -e $RUN/gates/$v.running ] && [ -e $RUN/nets/$v.pt ]; then
      touch $RUN/gates/$v.running
      AZ_NET=$RUN/nets/$v.pt AZ_SIMS=64 "$PY" gate.py $RUN/gates/$v.json --games 40 --seed 7000000 > $RUN/gates/$v.log 2>&1
      rm -f $RUN/gates/$v.running
    fi
  fi
  sleep 60
done
