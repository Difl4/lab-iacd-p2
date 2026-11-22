#!/bin/bash
# The resolution ladder (13 Nov, Tiago): exact 15x15 window + 8 nearest heads + the board beyond the window as
# foveated bands / uniform 4x4 / uniform 2x2, value targets tau 0.01, the first 100 pool games. (The exact rung: the
# summed whole-board net on value targets, desktop value_plain_100.)
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; R=$F/results
for L in u4 u2; do
  FOVEA_LAYOUT=$L WORKERS=4 taskset -c 1,3,5,7 nice -n 5 "$PY" $F/fovea.py $F/data_$L $(cat $F/games.txt) > $F/build_$L.log 2>&1
done
[ -e $R/ladder_fovea_100.json ] || taskset -c 11 "$PY" $F/fovea_train.py $R/ladder_fovea_100.json --games 100 --passes 30 \
  --parts coarse heads --target value --tau 0.01 2>&1 | grep -v Warn | tail -1
for L in u4 u2; do
  [ -e $R/ladder_${L}_100.json ] || FOVEA_LAYOUT=$L taskset -c 11 "$PY" $F/fovea_train.py $R/ladder_${L}_100.json --games 100 \
    --passes 30 --parts coarse heads --target value --tau 0.01 --fdir $F/data_$L 2>&1 | grep -v Warn | tail -1
done
