#!/bin/bash
# The four foveated arms on all 340 pool games (Tiago: is the far board limited by too few examples?), once fovea.py
# has built all 360 game files (340 pool + 20 validation).
D=$HOME/lab-iacd-data/fovea
until [ "$(ls $D/data/*.npz 2>/dev/null | grep -vc tmp)" -ge 360 ]; do sleep 30; done
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
for arm in "window:" "heads:heads" "coarse:coarse" "fovea:coarse heads"; do
  name=${arm%%:*}; parts=${arm#*:}
  [ -e $D/results/${name}_340.json ] || taskset -c 11 "$PY" $D/fovea_train.py $D/results/${name}_340.json --games 340 \
    --passes 30 ${parts:+--parts $parts} 2>&1 | grep -v Warn
done
