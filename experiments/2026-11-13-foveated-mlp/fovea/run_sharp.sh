#!/bin/bash
# Sharper value targets (night 13->14 Nov): u2 design, 100 games, tau 0.005 and 0.002 (softer did worse).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD FOVEA_LAYOUT=u2
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
for tau in 0.005 0.002; do
  [ -e $F/results/lab_u2_value${tau}.json ] || taskset -c 1 "$PY" $F/fovea_train.py $F/results/lab_u2_value${tau}.json --games 100 --passes 30 \
    --parts coarse heads --fdir $F/data_u2 --target value --tau $tau 2>&1 | grep -v Warn | grep "^{" | cut -c1-150
done
