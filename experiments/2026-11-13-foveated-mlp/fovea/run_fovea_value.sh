#!/bin/bash
# The foveated MLP (coarse + heads) with value-weighted targets (tau 0.01, 0.02), 340 games, laptop GPU (13 Nov).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
D=$HOME/lab-iacd-data/fovea/results
for tau in 0.01 0.02; do
  [ -e $D/fovea_value_${tau}_340.json ] || taskset -c 11 "$PY" $HOME/lab-iacd-data/fovea/fovea_train.py $D/fovea_value_${tau}_340.json \
    --games 340 --passes 30 --parts coarse heads --target value --tau $tau 2>&1 | grep -v Warn | tail -1
done
