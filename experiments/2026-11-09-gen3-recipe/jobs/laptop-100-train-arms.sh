# train one net per arm (the loop's settings) on the laptop GPU, on each arm's 40 games from both machines
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
D=$HOME/lab-iacd-data
ARMS=${ARMS:-A H1 H2 H3}
EPOCHS=${EPOCHS:-5}
[ -n "${NOFETCH:-}" ] || for k in $(seq 20); do rsync -a --partial --timeout=60 desktop:leafbench/exp/ $D/exp_desktop/ && break; sleep 30; done
mkdir -p $D/nets
for arm in $ARMS; do
  dir=$D/train/$arm; rm -rf $dir; mkdir -p $dir
  for f in $D/exp/$arm/seed_*.npz $D/exp_desktop/$arm/seed_*.npz; do [ -e "$f" ] && ln -s "$f" $dir/; done
  echo "$arm: $(ls $dir | wc -l) games"
  PYTHONPATH="$HOME/lab-iacd-data/gputorch:/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python -m agents.mcts.train.train \
    --data $dir --crop 15 --hidden 256 128 --epochs $EPOCHS --policy-min-iterations 800 --save $D/nets/$arm.npz || exit 1
done
