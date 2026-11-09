#!/bin/bash
# Desktop share: budget curve parts 0,1 of 3 (5 workers each) and the board-variant games, seeds [first 16 of each size].
cd ~/leafbench
export PYTHONPATH=~/lab-iacd-tournament MCTS_NET=~/lab-iacd-p2-loop/loop/gen_002/candidate.npz MCTS_PUCT=1.0 MCTS_OPPONENTS=7
P=~/lab-iacd-tournament/.venv/bin/python
for k in 0 1; do nice -10 $P budget.py --search positions.pkl budget_part$k.jsonl --part $k 3 --workers 5 > budget_part$k.log 2>&1 & done
NET=~/lab-iacd-p2-loop/loop/gen_002/candidate.npz
for spec in "64 9100000" "96 9200000" "128 9300000"; do
  set -- $spec
  nice -10 $P -m agents.mcts.train.generate --seeds $2 $(($2 + 16)) --size $1 --out ~/lab-iacd-gen/variants/size$1 \
    --iterations 800 --net $NET --opponents 7 --budgets 25 400 --weak 8 --workers 9 >> variants.log 2>&1
  echo "$(date +%T) size $1 done" >> variants.log
done
wait
echo "$(date +%T) desktop share done" >> variants.log
