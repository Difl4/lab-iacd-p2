# Branch games on one machine: PAR processes, each its own block of branch numbers (FIRST + k*COUNT ...), one
# core each. Seats: branch.ME for the leaf's rider, branch.FIELD for the others; play_c is main's MCTS with
# MCTS_HOSTILE_C=1:0.5 (Duarte's kept-space arena, variant C), set here.
#   CODE=repo PY=python OUT=dir FIRST=n COUNT=per-process PAR=p STUDENT=weights.npz DEPS=dir bash branch.sh
cd "$CODE"
export MCTS_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$CODE"
export MCTS_NET_C="$CODE/agents/mcts/weights/net1.npz" MCTS_OPPONENTS_C=0 MCTS_COUNT_C=20 MCTS_HOSTILE_C=1:0.5
export MCTS_STRAIGHT_C="$CODE/agents/mcts/weights/straight_staff_open.json"
export MCTS_STUDENT="${STUDENT:?}" MCTS_STUDENT_DEPS="${DEPS:?}"
for k in $(seq 0 $((PAR - 1))); do
  nice -n 5 "$PY" -u experiments/2026-11-17-student/branch.py "$OUT" --first $((FIRST + k * COUNT)) --count $COUNT > "$OUT/log_$k.txt" 2>&1 &
done
wait
