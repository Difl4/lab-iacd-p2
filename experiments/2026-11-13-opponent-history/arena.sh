#!/bin/bash
# Paired games at a fixed 800 iterations a move (MCTS_ITERATIONS: equal budget), net1 in every arm of ours; only the
# model of the simulated opponents differs, every opponent moved by it (MCTS_OPPONENTS=0, no counting):
#   play   = today's table: P(straight | previous move, free moves, wall ahead), turns split evenly
#            (weights/straight_selfplay_open.json)
#   play_b = the history table (weights/ladder_selfplay_r2.npz): + straights in a row, left and right learned
#   play_c = + side of the last turn (ladder_selfplay_r3.npz)
#   play_d = + side of the turn before, + this run against the run before (ladder_selfplay_r5.npz)
#   play_e = play_d with the walls to the left and right in every rung (ladder_selfplay_sides_r6.npz)
# The history tables are fitted on loop/gen_001 + gen_002, the open game (agents.mcts.train.ladder).
# 3 seats each + 1 greedy_space (16 riders, as the tournament is expected to have), seats rotated by seed; one tree, one thread a game; open game only (--stop-sealed),
# every game's moves saved. A pool of at most MAX games at once; a worker claims the first seed with no seed_S.txt.
# Env: CODE (a frozen copy of the tree), PY, OUT, FIRST, COUNT, MAX, ITER (800), EXTRA (tron.evaluate options).
# Stop: touch $OUT/HALT (no new game starts; running games finish). Started seeds are never rerun.
cd "${CODE:?}" || exit 1
N1=$PWD/agents/mcts/weights/net1.npz
W=$PWD/agents/mcts/weights
unset MCTS_NET MCTS_COUNT MCTS_CARRY MCTS_PREV
export MCTS_NET=$N1 MCTS_NET_B=$N1 MCTS_NET_C=$N1 MCTS_NET_D=$N1 MCTS_NET_E=$N1
export MCTS_OPPONENTS=0 MCTS_OPPONENTS_B=0 MCTS_OPPONENTS_C=0 MCTS_OPPONENTS_D=0 MCTS_OPPONENTS_E=0
export MCTS_STRAIGHT=$W/straight_selfplay_open.json MCTS_COUNT=
export MCTS_LADDER_B=$W/ladder_selfplay_r2.npz MCTS_LADDER_C=$W/ladder_selfplay_r3.npz
export MCTS_LADDER_D=$W/ladder_selfplay_r5.npz MCTS_LADDER_E=$W/ladder_selfplay_sides_r6.npz
export MCTS_THREADS=1 MCTS_PUCT=1.0 MCTS_ITERATIONS=${ITER:-800} MCTS_PROBE=0 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=$PWD
PY=${PY:?}; OUT=${OUT:?}; FIRST=${FIRST:?}; COUNT=${COUNT:?}; MAX=${MAX:?}; EXTRA=${EXTRA:-}
mkdir -p "$OUT"
run_seed() {
  local s=$1 seats=() t0 rc
  for _ in 1 2 3; do seats+=(agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play_c agents.mcts.play:play_d agents.mcts.play:play_e); done
  while [ ${#seats[@]} -lt 16 ]; do seats+=(agents.greedy_space.play:play); done
  local k=$((s % 16)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  t0=$(date +%s)
  nice -n 5 "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed "$s" --stop-sealed --timeout 1 --workers 1 \
    $EXTRA --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1
  rc=$?          # kept now: a $(date) in the line below would replace it
  echo "$(date '+%F %T') seed $s: exit $rc after $(( ($(date +%s) - t0) / 60 )) min (pool of $MAX)" >> "$OUT/run.log"
}
worker() {
  local s c pid
  while [ ! -e "$OUT/HALT" ]; do
    exec 9> "$OUT/.claim"; flock 9
    s=""
    for ((c = FIRST; c < FIRST + COUNT; c++)); do
      [ -e "$OUT/seed_$c.txt" ] || { s=$c; break; }
    done
    [ -z "$s" ] && { flock -u 9; return; }
    : > "$OUT/seed_$s.txt"
    flock -u 9
    run_seed "$s" 9>&-
  done
}
for ((j = 0; j < MAX; j++)); do worker & done
wait
echo "$(date '+%F %T') pool done: $(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT" >> "$OUT/run.log"
