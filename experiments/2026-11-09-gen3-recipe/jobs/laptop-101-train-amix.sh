# "A+mix" (the board question): arm A's 40 games + 8 64² games + 5 real-trail games (~25% non-plain), same settings
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
D=$HOME/lab-iacd-data
dir=$D/train/AMIX; rm -rf $dir; mkdir -p $dir
for f in $D/train/A/seed_*.npz; do ln -s "$(readlink -f $f)" $dir/; done
for f in $(ls $D/variants/size64/seed_*.npz | head -8) $(ls $D/obstacles/size128_trails/seed_*.npz | head -5); do ln -s "$f" $dir/; done
echo "AMIX: $(ls $dir | wc -l) games"
PYTHONPATH="$HOME/lab-iacd-data/gputorch:/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python -m agents.mcts.train.train \
  --data $dir --crop 15 --hidden 256 128 --epochs 5 --policy-min-iterations 800 --save $D/nets/AMIX.npz
