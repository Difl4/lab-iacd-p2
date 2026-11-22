#!/bin/bash
# Ring growth arms (13 Nov), once locality v2 has all 20 pilot games: grow_full (curriculum), grow_all, direct, fixed7.
D=$HOME/lab-iacd-data
until [ "$(ls $D/locality20_v2/*.npz 2>/dev/null | grep -vc tmp)" -ge 20 ]; do sleep 60; done
cd $D/loop_table/code || exit 1
export PYTHONPATH=$PWD
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
for arm in grow_full grow_all direct fixed7; do
  [ -e $D/fovea/results/grow_${arm}_20.json ] || taskset -c 1 "$PY" $D/fovea/grow_train.py $arm $D/fovea/results/grow_${arm}_20.json 2>&1 | grep -v Warn | tail -1
done
