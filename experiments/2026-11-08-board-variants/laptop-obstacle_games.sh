#!/bin/bash
# Obstacle layouts against plain 128² (the 24 variant games are the baseline: same net, budgets, weak riders).
# 12 games per layout, seeds 9400000+ (one block per layout). Governor: CPUs 0,2,..,14 while a guarded unit runs.
REPO="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
D=~/lab-iacd-data
NET=$D/laptop_ws/loop/gen_002/candidate.npz
GUARDS='ceo-slot@* ceo-audits.service ceo-escalate.service *-agent-slot@* *-agent-audit.service *-awf-step.service
        *-awf-summary.service local-collect.service local-collect-probe.service daily-audit.service m3-settle.service
        srml-repair-cycle@*'
cd "$REPO"
( k=0; for kind in built:open built:almost built:closed trails; do
    s=$((9400000 + 10000 * k)); k=$((k + 1))
    PYTHONPATH="$REPO" NUMBA_NUM_THREADS=1 nice -10 "$REPO/.venv/bin/python" -m agents.mcts.train.generate --seeds $s $((s + 12)) \
      --out $D/obstacles/${kind/:/_} --iterations 800 --net $NET --opponents 7 --budgets 25 400 --weak 8 --workers 13 \
      --obstacles $kind --obstacle-games $D/laptop_games/gen_002 >> $D/obstacles.log 2>&1
    echo "$(date +%T) $kind done" >> $D/obstacles.log
  done ) &
main=$!
while kill -0 $main 2>/dev/null; do
  if [ -n "$(systemctl list-units --no-legend --state=active,activating $GUARDS 2>/dev/null)" ]; then cpus=0-15:2; else cpus=0-15; fi
  for pid in $(pgrep -f "agents[.]mcts[.]train[.]generate --seeds 94"); do for q in $pid $(pgrep -P $pid); do taskset -a -p -c $cpus $q > /dev/null 2>&1; done; done
  sleep 30
done
