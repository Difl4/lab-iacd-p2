# W (the weak-rider question): wait for the desktop's 24 arm-W games, fetch them, train with the same settings
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
D=$HOME/lab-iacd-data
until [ "$(ssh -n -o ConnectTimeout=10 desktop 'ls ~/leafbench/exp/W/seed_*.npz 2>/dev/null | wc -l')" -ge 24 ] 2>/dev/null; do sleep 120; done
for k in $(seq 20); do rsync -a --partial --timeout=60 desktop:leafbench/exp/W/ $D/exp_desktop/W/ && break; sleep 30; done
dir=$D/train/W; rm -rf $dir; mkdir -p $dir
for f in $D/exp/W/seed_*.npz $D/exp_desktop/W/seed_*.npz; do ln -s "$f" $dir/; done
echo "W: $(ls $dir | wc -l) games"
PYTHONPATH="$HOME/lab-iacd-data/gputorch:/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python -m agents.mcts.train.train \
  --data $dir --crop 15 --hidden 256 128 --epochs 5 --policy-min-iterations 800 --save $D/nets/W.npz
