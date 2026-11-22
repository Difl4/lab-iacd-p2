#!/bin/bash
# Label experiments on the 2x2 design (13->14 Nov night), 100 games, laptop GPU: P(best) targets (c 1.0, 0.5), the
# 3,200 relabels' values (value tau .01; P(best) c 1.0); baseline ladder_u2_100 (value tau .01, 800-iteration labels).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD FOVEA_LAYOUT=u2
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; R=$F/results; L=$HOME/lab-iacd-data/relabel3200b
C="--games 100 --passes 30 --parts coarse heads --fdir $F/data_u2"
run() { local name=$1; shift; [ -e $R/$name.json ] || taskset -c 1 "$PY" $F/fovea_train.py $R/$name.json $C "$@" 2>&1 | grep -v Warn | grep -E "best targets|^\{" | cut -c1-200; }
run lab_u2_best1 --target best --c 1.0
run lab_u2_best05 --target best --c 0.5
run lab_u2_value01_r3200 --target value --tau 0.01 --labels-dir $L
run lab_u2_best1_r3200 --target best --c 1.0 --labels-dir $L
echo "labels done"
