#!/bin/bash
# 2x2-design inputs (FOVEA_LAYOUT=u2) for pool games 101-340 (13->14 Nov night), laptop even CPUs (half: stock-rank).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u2 WORKERS=8
taskset -c 0,2,4,6,8,10,12,14 nice -n 5 "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python" \
  $HOME/lab-iacd-data/fovea/fovea.py $HOME/lab-iacd-data/fovea/data_u2 $(sed -n 101,340p $HOME/lab-iacd-data/curve/split/pool.txt) \
  > $HOME/lab-iacd-data/fovea/build_u2_rest.log 2>&1
