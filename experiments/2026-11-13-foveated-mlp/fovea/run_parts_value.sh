#!/bin/bash
# Which part of the far information carries the gain (13 Nov): heads only, coarse only, value targets tau 0.01, 340 games.
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
D=$HOME/lab-iacd-data/fovea/results
for arm in "heads:heads" "coarse:coarse"; do
  name=${arm%%:*}; parts=${arm#*:}
  [ -e $D/${name}_value_0.01_340.json ] || taskset -c 11 "$PY" $HOME/lab-iacd-data/fovea/fovea_train.py $D/${name}_value_0.01_340.json \
    --games 340 --passes 30 --parts $parts --target value --tau 0.01 2>&1 | grep -v Warn | tail -1
done
