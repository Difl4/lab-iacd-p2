# H3, laptop share: H1 with full moves as K trees (K by the rule fixed before the result from label_splits.jsonl), 16 games
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
D=$HOME/lab-iacd-data
SPLITS=${SPLITS:-$D/label_splits.jsonl}
COMP=${COMP:-$D/budget_compet.jsonl}
OUT=${OUT:-$D/exp/H3}
GAMES=${GAMES:-16}
EXTRA=${EXTRA:-}
K=$(python3 $HOME/leafbench/choose_split.py "$SPLITS" "$COMP") || exit 1
echo "H3 trees: $K"
[ -n "${NOPUSH:-}" ] || for k in 1 2 3 4 5; do scp -q -o ConnectTimeout=15 "$SPLITS" desktop:leafbench/label_splits.jsonl && break; sleep 20; done
echo "$(date +%s) start H3"
PYTHONPATH="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python -m agents.mcts.train.generate --seeds 9530000 $((9530000 + GAMES)) \
  --out "$OUT" --iterations 800 --budgets 25 400 --weak 8 --net "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/agents/mcts/weights/net1.npz" --opponents 7 \
  --workers 14 --caps 0.4 200 1600 800 --caps-trees $K $EXTRA || exit 1
echo "$(date +%s) end H3"
