#!/bin/bash
# Root-frame (drift) training (night 13->14 Nov): u4 inputs with the exterior from a random 0-10 moves back
# (FOVEA_DRIFT=10) for 100 pool + 20 val games, value tau .01, then scored with the exterior 0/5/10 moves back.
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
until [ "$(ls $F/data_u4/*.npz 2>/dev/null | grep -vc tmp)" -ge 360 ]; do sleep 30; done      # the u4 build has the CPUs first
FOVEA_DRIFT=10 WORKERS=12 taskset -c 0,2,3,4,5,6,7,8,9,10,12,14 nice -n 5 "$PY" $F/fovea.py $F/data_u4_drift $(cat $F/games.txt) > $F/build_u4_drift.log 2>&1
taskset -c 13 "$PY" $F/fovea_train.py $F/results/drift_u4_value01_100.json --games 100 --passes 30 --parts coarse heads \
  --fdir $F/data_u4_drift --target value --tau 0.01 2>&1 | grep -v Warn | grep "^{" | cut -c1-120
taskset -c 13 "$PY" $F/drift_eval.py $F/results/drift_u4_value01_100.pt --drifts 0 5 10 2>&1 | grep -v Warn
