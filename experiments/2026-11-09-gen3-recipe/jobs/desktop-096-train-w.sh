# W's net (the weak-rider question) on the desktop CPU, once its 24 games are done (queue order: after 095)
cd ~/lab-iacd-work
for k in $(seq 20); do [ "$(ls ~/leafbench/exp_laptop/W/seed_*.npz 2>/dev/null | wc -l)" -ge 16 ] && break; sleep 60; done
dir=~/leafbench/train/W; rm -rf $dir; mkdir -p $dir
for f in ~/leafbench/exp/W/seed_*.npz ~/leafbench/exp_laptop/W/seed_*.npz; do ln -s "$f" $dir/; done
echo "W: $(ls $dir | wc -l) games"
PYTHONPATH=~/lab-iacd-work NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=8 nice -10 ~/lab-iacd-p2-loop/.venv/bin/python -m agents.mcts.train.train \
  --data $dir --crop 15 --hidden 256 128 --epochs 5 --policy-min-iterations 800 --save ~/leafbench/nets/W.npz
