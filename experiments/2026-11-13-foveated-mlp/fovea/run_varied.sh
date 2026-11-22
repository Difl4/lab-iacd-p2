#!/bin/bash
# Varied positions (21 Nov, Tiago: the full-second games and the staff's daily games, more opponents): shards of 300
# positions a game labelled by the loop's own search (varied_shards.py, checked to reproduce loop labels exactly),
# u4 drift features (K 8), then 3 arms x 3 seeds, value tau .01: LOOP_EQ (loop games of the same sample count),
# VARIED, LOOP340+VARIED; scored on refset v2 half B (drift_eval at drift 0). Staff games of 21 Nov held out.
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD:$HOME/lab-iacd-data/fovea NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; V=$HOME/lab-iacd-data/varied
mkdir -p $V/split_loopeq $V/split_varied $V/split_all
STAFF=$("$PY" -c "import json; print(' '.join('$HOME/lab-iacd-data/staff_games/archive/' + r['file'] for r in map(json.loads, open('$HOME/lab-iacd-data/staff_games/archive/index.jsonl')) if r['staff_seed'] <= 40))")   # seeds 41-44 = 21 Nov: held out
echo "staff games for training: $(echo $STAFF | wc -w)"
nice -n 5 "$PY" $F/varied_shards.py $V/shards $STAFF $HOME/lab-iacd-data/{opp_model,mixed_arena,net_arena}/games/*.json --per-game 300 --workers 3 2>&1 | grep -v Warn
FOVEA_DRIFT=10 WORKERS=3 nice -n 5 "$PY" $F/fovea.py $V/feat $V/shards/*.npz 2>&1 | grep -v Warn
ln -sf $F/data_u4_drift_k8s/*.npz $V/feat/ 2>/dev/null       # the loop games' features (K 8 slices) beside them
"$PY" - "$V" <<'PY'
import glob, sys, numpy as np
V = sys.argv[1]
loop = open(f"{__import__('os').path.expanduser('~')}/lab-iacd-data/curve/split/pool.txt").read().split()[:340]
var = sorted(glob.glob(f"{V}/shards/*.npz"))
nv = sum(len(np.load(p)["value"]) for p in var)
eq, n = [], 0
for p in loop:
    if n >= nv: break
    eq.append(p); n += len(np.load(p)["value"])
rng = np.random.default_rng(0); allp = loop + var; rng.shuffle(allp)
for name, ps in (("loopeq", eq), ("varied", var), ("all", allp)):
    open(f"{V}/split_{name}/pool.txt", "w").write("\n".join(ps) + "\n")
    print(name, len(ps), "games", flush=True)
print("varied samples", nv, "loop_eq samples", n, flush=True)
PY
for s in 0 1 2; do
  for arm in loopeq varied all; do
    o=$V/results/${arm}_s$s; mkdir -p $V/results
    n=$(wc -l < $V/split_$arm/pool.txt)
    FOVEA_K=8 "$PY" $F/fovea_train.py $o.json --games $n --passes 30 --parts coarse heads --split $V/split_$arm \
      --fdir $V/feat --target value --tau 0.01 --seed $s 2>&1 | grep -v Warn | grep "^{" | cut -c1-160
    FOVEA_K=8 "$PY" $F/drift_eval.py $o.pt --drifts 0 2>&1 | grep -v Warning
  done
done
echo done
