#!/bin/bash
# Value-weighted targets (Tiago 13 Nov) vs visit targets, window MLP 256-128, 340 games; plus the visit baseline again
# (now with its weights saved for the reference set v2).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
D=$HOME/lab-iacd-data/fovea/results
[ -e $D/vt_visits_340.json ] || taskset -c 11 "$PY" $HOME/lab-iacd-data/fovea/fovea_train.py $D/vt_visits_340.json --games 340 --passes 30 2>&1 | grep -v Warn | tail -1
for tau in 0.01 0.02 0.05; do
  [ -e $D/vt_value_${tau}_340.json ] || taskset -c 11 "$PY" $HOME/lab-iacd-data/fovea/fovea_train.py $D/vt_value_${tau}_340.json \
    --games 340 --passes 30 --target value --tau $tau 2>&1 | grep -v Warn | grep -E "value targets|^\{" | tail -2
done
