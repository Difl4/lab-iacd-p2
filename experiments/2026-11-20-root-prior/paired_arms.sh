# Paired games at 128 with 16 riders, no filler: the ARMS (space-separated module:fn) repeated to 16 seats, rotated by
# seed; THREADS trees per seat (one core per game when 1); ITERS pins the iterations per move (MCTS_ITERATIONS; empty = 1 s by the clock).
#   CODE=repo PY=python OUT=dir FIRST=seed COUNT=n PAR=p ARMS="a b c d" [ITERS=800] [NO_START_AFTER=1745] bash paired_arms.sh
# THREADS (default 1) trees per seat; CPUS=list pins each game (taskset) to those CPUs: the tournament is 8 cores per
# player, moves in turn (staff logs), so THREADS=8 PAR=1 CPUS=<8 physical cores> is one game of it.
# NB_THREADS (default THREADS) numba threads; BUDGET_MODEL (agents.mcts.play.budget_model) pins each move's iterations
# per tree to the measured tournament budget, so a game may run its 8 trees on one core: TIMEOUT (default 1.5, the tournament's) then
# has to allow it (e.g. THREADS=8 NB_THREADS=1 TIMEOUT=60).
# NO_START_AFTER=HHMM: from that clock time on no new game starts, for good (OUT/.closed; running ones finish).
cd "$CODE"
mkdir -p "$OUT"
T=${THREADS:-1}
export MCTS_THREADS=$T NUMBA_NUM_THREADS=${NB_THREADS:-$T} OMP_NUM_THREADS=1 CPUS TIMEOUT=${TIMEOUT:-1.5} PYTHONPATH="$CODE" OUT PY ARMS NO_START_AFTER MAXT=${MAXT:-2000}
[ -n "$ITERS" ] && export MCTS_ITERATIONS=$ITERS
[ -n "$BUDGET_MODEL" ] && export MCTS_BUDGET_MODEL=$BUDGET_MODEL
seq "${FIRST:?}" $((FIRST + ${COUNT:?} - 1)) | xargs -P "${PAR:?}" -I{} bash -c '
  s={}; [ -s "$OUT/seed_$s.json" ] && exit 0
  [ -e "$OUT/.closed" ] && exit 0
  [ -n "$NO_START_AFTER" ] && [ $(date +%H%M) -ge $NO_START_AFTER ] && { touch "$OUT/.closed"; exit 0; }
  arms=($ARMS); seats=(); while [ ${#seats[@]} -lt 16 ]; do seats+=("${arms[@]}"); done; seats=("${seats[@]:0:16}")
  k=$((s % 16)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  pin=(); [ -n "$CPUS" ] && pin=(taskset -c "$CPUS")
  nice -n 5 "${pin[@]}" "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed $s --stop-sealed --timeout $TIMEOUT --max-turns $MAXT --workers 1 --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1'
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT"
