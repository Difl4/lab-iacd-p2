#!/bin/bash
# The best design at 340 games (night 13->14 Nov): u4 exterior (ties u2 on decisive positions, fits the laptop GPU),
# value tau .01, 2 seeds; inputs for pool 101-340 built first. Compare: ladder_u4_100 (decisive .685).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
WORKERS=12 taskset -c 0,2,3,4,5,6,7,8,9,10,12,14 nice -n 5 "$PY" $F/fovea.py $F/data_u4 $(sed -n 101,340p $HOME/lab-iacd-data/curve/split/pool.txt) > $F/build_u4_rest.log 2>&1
for sd in 0 1; do
  [ -e $F/results/u4_value01_340_s$sd.json ] || taskset -c 1 "$PY" $F/fovea_train.py $F/results/u4_value01_340_s$sd.json --games 340 --passes 30 \
    --parts coarse heads --fdir $F/data_u4 --target value --tau 0.01 --seed $sd 2>&1 | grep -v Warn | grep "^{" | cut -c1-160
done
