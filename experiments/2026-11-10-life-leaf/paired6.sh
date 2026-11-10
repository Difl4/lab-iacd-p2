# Paired games in the tournament's shape: 6 riders on 128x128, two seats of each MCTS variant (play = A, play_b = B)
# and two greedy_space, seats rotated by seed. One core per seat, a fixed budget per move, open game only
# (--stop-sealed), a turn limit above the staff's longest game (2688). Variants differ by MCTS_<NAME>_B settings
# (agents/mcts/play.py, setting()); everything else is the default agent (net1, opponents 7). SEATS replaces the
# seats (one_game.sh), e.g. three variants play / play_b / play_c, two seats each, with EXTRA_B and EXTRA_C.
#   CODE=. PY=python OUT=results/run1 FIRST=9910000 COUNT=48 PAR=8 BUDGET=0.25 EXTRA_B="MCTS_LEAF_B=life" bash paired6.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CODE"
FIRST=${FIRST:?}; COUNT=${COUNT:?}; PAR=${PAR:?}; BUDGET=${BUDGET:?}
mkdir -p "$OUT"
NET1="$CODE/agents/mcts/weights/net1.npz"          # both seats the default agent's net and radius, explicitly
export MCTS_NET="$NET1" MCTS_NET_B="$NET1" MCTS_NET_C="$NET1" MCTS_NET_D="$NET1" MCTS_OPPONENTS=7 MCTS_PUCT=1.0
export SEATS
export MCTS_THREADS=1 NUMBA_NUM_THREADS=1 MCTS_BUDGET_S="$BUDGET" PYTHONPATH="$CODE" OUT PY
[ -n "${EXTRA_B:-}${EXTRA_C:-}" ] && export ${EXTRA_B:-} ${EXTRA_C:-}   # the variants' own settings
seq -f %.0f $FIRST $((FIRST + COUNT - 1)) | xargs -P $PAR -n 1 bash "$HERE/one_game.sh"
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT"
