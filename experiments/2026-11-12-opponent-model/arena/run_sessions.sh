#!/bin/bash
# The counting arena: sessions of LEN games in one process each (session.py), one session per CPU of CPUS at a time
# (the minimax agents play by the clock, so one process per physical core). Session k plays seeds
# FIRST + k LEN ... ; a worker claims the first session with no session_K.txt. Net1 at a fixed MCTS_ITERATIONS in
# every arm of ours, 2 seats each; only the model of the simulated opponents differs:
#   play   = radius7: the net moves those within 7 cells, the rest any free move alike (the agent on main today)
#   play_b = the staff-games table (open game) for every opponent, previous move at the root forgotten (as the
#            12 Nov paired games ran it)
#   play_c = play_b with the previous move at the root known
#   play_d = play_c + counting: each opponent's rows moved by what it is seen to do in the game (MCTS_COUNT=20)
#   play_e = play_d + carry-over: a later game of the session starts from the earlier games' rates (MCTS_CARRY=40)
# and 7 others: mm_fill x2, mm_ordering x2, mm_paranoid_all, mm_brs, greedy_space (MM_TIME seconds a move).
# Env: CODE (the frozen tree), PY, OUT, FIRST, LEN, SESSIONS, CPUS, WAIT_FOR (a file to wait for a line "pool done"
# in, before starting), EXTRA (session.py options), ITER, MM_TIME. Stop: touch $OUT/HALT (running sessions finish).
HERE=$(dirname "$(readlink -f "$0")")
cd "${CODE:?}" || exit 1
N1=$PWD/agents/mcts/weights/net1.npz; T=$PWD/agents/mcts/weights/straight_staff_open.json
unset MCTS_NET MCTS_COUNT MCTS_CARRY MCTS_PREV
export MCTS_STRAIGHT= MCTS_OPPONENTS=7
export MCTS_NET_B=$N1 MCTS_NET_C=$N1 MCTS_NET_D=$N1 MCTS_NET_E=$N1
export MCTS_OPPONENTS_B=0 MCTS_OPPONENTS_C=0 MCTS_OPPONENTS_D=0 MCTS_OPPONENTS_E=0
export MCTS_STRAIGHT_B=$T MCTS_STRAIGHT_C=$T MCTS_STRAIGHT_D=$T MCTS_STRAIGHT_E=$T
export MCTS_PREV_B=0 MCTS_COUNT_D=20 MCTS_COUNT_E=20 MCTS_CARRY_E=40
export MCTS_THREADS=1 MCTS_PUCT=1.0 MCTS_ITERATIONS=${ITER:-800} NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD
PY=${PY:?}; OUT=${OUT:?}; FIRST=${FIRST:?}; LEN=${LEN:?}; SESSIONS=${SESSIONS:?}; CPUS=${CPUS:?}; EXTRA=${EXTRA:-}
mkdir -p "$OUT"
if [ -n "$WAIT_FOR" ]; then
  echo "$(date '+%F %T') waiting for 'pool done' in $WAIT_FOR" >> "$OUT/run.log"
  until grep -q 'pool done' "$WAIT_FOR" 2>/dev/null || [ -e "$OUT/HALT" ]; do sleep 60; done
fi
worker() {
  local cpu=$1 k t0 rc
  while [ ! -e "$OUT/HALT" ]; do
    exec 9> "$OUT/.claim"; flock 9
    k=""
    for ((c = 0; c < SESSIONS; c++)); do [ -e "$OUT/session_$c.txt" ] || { k=$c; break; }; done
    [ -z "$k" ] && { flock -u 9; return; }
    : > "$OUT/session_$k.txt"; flock -u 9
    t0=$(date +%s)
    nice -n 5 taskset -c "$cpu" "$PY" "$HERE/session.py" --out "$OUT" --first $((FIRST + k * LEN)) --games "$LEN" \
      --mm-time "${MM_TIME:-0.25}" $EXTRA > "$OUT/session_$k.txt" 2>&1 9>&-
    rc=$?          # kept now: a $(date) in the line below would replace it
    echo "$(date '+%F %T') session $k (cpu $cpu, $LEN games from $((FIRST + k * LEN))): exit $rc after $(( ($(date +%s) - t0) / 60 )) min" >> "$OUT/run.log"
  done
}
for cpu in $CPUS; do worker "$cpu" & done
wait
echo "$(date '+%F %T') sessions done: $(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT" >> "$OUT/run.log"
