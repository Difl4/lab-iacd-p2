# H3, desktop share: games 16-39; K by the rule fixed before the result once the laptop has sent label_splits.jsonl
cd ~/leafbench
until [ -s label_splits.jsonl ] && [ "$(wc -l < label_splits.jsonl)" -ge 300 ]; do sleep 60; done
K=$(python3 choose_split.py label_splits.jsonl budget_compet.jsonl) || exit 1
echo "H3 trees: $K"
cd ~/lab-iacd-work
echo "$(date +%s) start H3"
PYTHONPATH=~/lab-iacd-work NUMBA_NUM_THREADS=1 nice -10 ~/lab-iacd-tournament/.venv/bin/python -m agents.mcts.train.generate --seeds 9530016 9530040 \
  --out ~/leafbench/exp/H3 --iterations 800 --budgets 25 400 --weak 8 --net ~/lab-iacd-work/agents/mcts/weights/net1.npz --opponents 7 \
  --workers 18 --caps 0.4 200 1600 800 --caps-trees $K || exit 1
echo "$(date +%s) end H3"
