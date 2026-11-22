# Paired 1 s games at 128 with 17 riders: the student (agent.py), the MCTS as on main (territory leaf) and the MCTS
# with the learned leaf value (value_plugs), REPS seats each, greedy_space for the rest; seats rotated by seed; one
# core per game (MCTS_THREADS=1), open game only (--stop-sealed), moves saved.
#   CODE=repo PY=python OUT=dir FIRST=seed COUNT=n PAR=p REPS=5 STUDENT=u4ctx.npz CTX=run5.pt DEPS=dir bash paired.sh
# (DEPS: a folder holding 2026-11-10-root-cnn's code, which main lacks). Every MCTS: main's defaults (net1, the
# opponent table for every opponent, counting).
cd "$CODE"
FIRST=${FIRST:?}; COUNT=${COUNT:?}; PAR=${PAR:?}; REPS=${REPS:?}
mkdir -p "$OUT"
export MCTS_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$CODE"
export MCTS_NET_B="$CODE/agents/mcts/weights/net1.npz" MCTS_VALUE_B="$CODE/agents/mcts/weights/value_plugs.npz"
export MCTS_OPPONENTS_B=0 MCTS_STRAIGHT_B="$CODE/agents/mcts/weights/straight_staff_open.json" MCTS_COUNT_B=20
export MCTS_STUDENT="${STUDENT:?}" MCTS_STUDENT_CTX="${CTX:?}" MCTS_STUDENT_DEPS="${DEPS:?}"
export REPS OUT PY MAXT=${MAXT:-2000} ARMS="${ARMS:-}" MCTS_STUDENT_B="${STUDENT_B:-}"
export MCTS_STUDENT_EVERY=${EVERY:-10} MCTS_STUDENT_DEVICE=${DEVICE:-cpu}   # one core per game: the CNN as in runs 1-4
# ARMS (space-separated seats, default student/MCTS/learned) and STUDENT_B (play_b's student): the gate between students
seq $FIRST $((FIRST + COUNT - 1)) | xargs -P $PAR -I{} bash -c '
  s={}; [ -s "$OUT/seed_$s.json" ] && exit 0
  all=(${ARMS:-experiments.2026-11-17-student.agent:play agents.mcts.play:play agents.mcts.play:play_b})
  seats=(); for r in $(seq $REPS); do seats+=("${all[@]}"); done
  while [ ${#seats[@]} -lt 17 ]; do seats+=(agents.greedy_space.play:play); done
  k=$((s % 17)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  nice -n 5 "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed $s --stop-sealed --timeout 1 --max-turns $MAXT --workers 1 --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1'
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT"
