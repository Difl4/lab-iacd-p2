# budget decision experiment, desktop share: games 16-39 of each arm, net1, 17 riders, 128²
cd ~/lab-iacd-work
NET=~/lab-iacd-work/agents/mcts/weights/net1.npz
COMMON="--iterations 800 --budgets 25 400 --weak 8 --net $NET --opponents 7 --workers 18"
for spec in "A 9500016" "H1 9510016 --caps 0.4 200 1600 800" "H2 9520016 --caps 0.5 200 1600 800 --caps-later-share 0.25"; do
  set -- $spec; arm=$1; s=$2; shift 2
  echo "$(date +%s) start $arm"
  PYTHONPATH=~/lab-iacd-work NUMBA_NUM_THREADS=1 nice -10 ~/lab-iacd-tournament/.venv/bin/python -m agents.mcts.train.generate --seeds $s $((s + 24)) --out ~/leafbench/exp/$arm $COMMON "$@"
  echo "$(date +%s) end $arm"
done
