#!/bin/bash
# run_varied.sh's training and scoring step again (the first pass had no val.txt in the splits; errors now shown).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD:$HOME/lab-iacd-data/fovea NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1 FOVEA_K=8
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; V=$HOME/lab-iacd-data/varied
for s in 0 1 2; do
  for arm in loopeq varied all; do
    o=$V/results/${arm}_s$s
    n=$(wc -l < $V/split_$arm/pool.txt)
    "$PY" $F/fovea_train.py $o.json --games $n --passes 30 --parts coarse heads --split $V/split_$arm \
      --fdir $V/feat --target value --tau 0.01 --seed $s 2>&1 | grep -v Warning | grep -v "^ *warn" | tail -2 | cut -c1-200
    "$PY" $F/drift_eval.py $o.pt --drifts 0 2>&1 | grep -v Warning | tail -2
  done
done
echo done
