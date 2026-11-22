#!/bin/bash
# Every opponent's head (21 Nov, Tiago: why does the MLP only use the 8 closest?): the drift-trained u4 MLP (the root
# prior's, weights/fovea_u4_drift.npz) at K = 15 head slots vs K = 8, same 100 + 20 games, same drift draws (seeded per
# game), value tau .01, 5 seeds each; scored on refset v2 half B (drift_eval: decisive pass, regret).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
FOVEA_K=15 FOVEA_DRIFT=10 WORKERS=3 taskset -c 11,13,15 nice -n 5 "$PY" $F/fovea.py $F/data_u4_drift_k15 $(cat $F/games.txt) > $F/build_u4_drift_k15.log 2>&1
[ "$(ls $F/data_u4_drift_k15/*.npz | grep -vc tmp)" -ge 120 ] || { echo "build incomplete"; exit 1; }
for s in 0 1 2 3 4; do
  for k in 8 15; do
    d=$F/data_u4_drift; [ $k = 15 ] && d=$F/data_u4_drift_k15
    o=$F/results/kheads_k${k}_s$s
    FOVEA_K=$k taskset -c 15 "$PY" $F/fovea_train.py $o.json --games 100 --passes 30 --parts coarse heads \
      --fdir $d --target value --tau 0.01 --seed $s 2>&1 | grep -v Warn | grep "^{" | cut -c1-160
    FOVEA_K=$k taskset -c 15 "$PY" $F/drift_eval.py $o.pt --drifts 0 10 2>&1 | grep -v Warn
  done
done
echo done
