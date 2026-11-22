#!/bin/bash
# Does K = 15 need more data (21 Nov, Tiago)? Both arms at 340 games: pool 101-340 built at K = 15 (drift seeded per
# game, as the first 120); K = 8 = the first 64 head columns of the same files (checked identical to data_u4_drift).
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea
while systemctl --user is-active -q lab-kheads; do sleep 30; done
FOVEA_K=15 FOVEA_DRIFT=10 WORKERS=3 taskset -c 11,13,15 nice -n 5 "$PY" $F/fovea.py $F/data_u4_drift_k15 $(sed -n 101,340p $HOME/lab-iacd-data/curve/split/pool.txt) > $F/build_u4_drift_k15_rest.log 2>&1
[ "$(ls $F/data_u4_drift_k15/*.npz | grep -vc tmp)" -ge 360 ] || { echo "build incomplete"; exit 1; }
mkdir -p $F/data_u4_drift_k8s
"$PY" - "$F" <<'PY'
import glob, os, sys, numpy as np
F = sys.argv[1]
for p in glob.glob(f"{F}/data_u4_drift_k15/*.npz"):
    dst = f"{F}/data_u4_drift_k8s/{os.path.basename(p)}"
    if not os.path.exists(dst):
        d = np.load(p); np.savez_compressed(dst, coarse=d["coarse"], heads=d["heads"][:, :64], drift=d["drift"])
old = np.load(f"{F}/data_u4_drift/seed_2000044.npz"); new = np.load(f"{F}/data_u4_drift_k8s/seed_2000044.npz")
assert np.array_equal(old["heads"], new["heads"]) and np.array_equal(old["coarse"], new["coarse"])
print("k8 slices", len(glob.glob(f"{F}/data_u4_drift_k8s/*.npz")))
PY
for s in 0 1 2; do
  for k in 8 15; do
    d=$F/data_u4_drift_k8s; [ $k = 15 ] && d=$F/data_u4_drift_k15
    o=$F/results/kheads340_k${k}_s$s
    FOVEA_K=$k taskset -c 15 "$PY" $F/fovea_train.py $o.json --games 340 --passes 30 --parts coarse heads \
      --fdir $d --target value --tau 0.01 --seed $s 2>&1 | grep -v Warn | grep "^{" | cut -c1-160
    FOVEA_K=$k taskset -c 15 "$PY" $F/drift_eval.py $o.pt --drifts 0 10 2>&1 | grep -v Warn
  done
done
echo done
