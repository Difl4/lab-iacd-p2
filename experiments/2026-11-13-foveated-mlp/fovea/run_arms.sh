#!/bin/bash
# The four foveated arms at 100 games (window / + heads / + coarse / foveated), once fovea.py has built all 120 games.
D=$HOME/lab-iacd-data/fovea
until [ "$(ls $D/data/*.npz 2>/dev/null | grep -vc tmp)" -ge 120 ]; do sleep 30; done
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
mkdir -p $D/results
for arm in "window:" "heads:heads" "coarse:coarse" "fovea:coarse heads"; do
  name=${arm%%:*}; parts=${arm#*:}
  [ -e $D/results/$name.json ] || taskset -c 11 "$PY" $D/fovea_train.py $D/results/$name.json --games 100 --passes 30 \
    ${parts:+--parts $parts} 2>&1 | grep -v Warn
done
