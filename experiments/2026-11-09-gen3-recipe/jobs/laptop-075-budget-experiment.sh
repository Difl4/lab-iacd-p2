# budget decision experiment, laptop share: 16 games per arm (A: 800 everywhere; H1, H2: playout caps), net1, 17 riders, 128²
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
NET="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/agents/mcts/weights/net1.npz"
OUT=${OUT:-$HOME/lab-iacd-data/exp}
GAMES=${GAMES:-16}
EXTRA=${EXTRA:-}
for spec in "A 9500000" "H1 9510000 --caps 0.4 200 1600 800" "H2 9520000 --caps 0.5 200 1600 800 --caps-later-share 0.25"; do
  set -- $spec; arm=$1; s=$2; shift 2
  echo "$(date +%s) start $arm"
  PYTHONPATH="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python -m agents.mcts.train.generate --seeds $s $((s + GAMES)) \
    --out "$OUT/$arm" --iterations 800 --budgets 25 400 --weak 8 --net "$NET" --opponents 7 --workers 14 "$@" $EXTRA || exit 1
  echo "$(date +%s) end $arm"
done
