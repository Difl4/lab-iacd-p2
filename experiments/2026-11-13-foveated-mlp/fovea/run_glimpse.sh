#!/bin/bash
# Glimpses (13 Nov, Tiago): exact 15x15 window + 8 heads + 2x2 exterior + exact 7x7 patches around the 4 nearest heads,
# value targets tau 0.01, 100 games; against the 2x2 rung without glimpses (ladder_u2_100).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
FOVEA_LAYOUT=u2 FOVEA_GLIMPSE=1 WORKERS=4 taskset -c 1,3,5,7 nice -n 5 "$PY" $F/fovea.py $F/data_u2g $(cat $F/games.txt) > $F/build_u2g.log 2>&1
FOVEA_LAYOUT=u2 taskset -c 11 "$PY" $F/fovea_train.py $F/results/ladder_u2g_100.json --games 100 --passes 30 \
  --parts coarse heads glimpse --target value --tau 0.01 --fdir $F/data_u2g 2>&1 | grep -v Warn | tail -1
