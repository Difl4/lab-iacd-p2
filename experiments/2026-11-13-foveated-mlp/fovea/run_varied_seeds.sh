#!/bin/bash
# More seeds (22 Nov): the combined arm (340 loop + varied) against the 340-loop baseline, same features folder.
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD:$HOME/lab-iacd-data/fovea NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1 FOVEA_K=8
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; V=$HOME/lab-iacd-data/varied
for s in 0 1 2 3 4 5 6 7; do
  for arm in loop340 all; do
    o=$V/results/${arm}_s$s; [ -e $o.pt ] && continue
    n=$(wc -l < $V/split_$arm/pool.txt)
    "$PY" $F/fovea_train.py $o.json --games $n --passes 30 --parts coarse heads --split $V/split_$arm \
      --fdir $V/feat --target value --tau 0.01 --seed $s 2>&1 | grep -v Warning | tail -1 | cut -c1-120
  done
done
for s in 0 1 2 3 4 5 6 7; do for arm in loop340 all; do "$PY" $F/drift_eval.py $V/results/${arm}_s$s.pt --drifts 0 2>&1 | grep -v Warning | tail -1; done; done
echo done
