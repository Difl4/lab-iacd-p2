# paired 1 s games: NETS (2-4 weight files, separated by |) x REPS seats each + greedy_space for the rest of 17, seats rotated by
# seed; one core per seat, open game only (--stop-sealed), moves saved. STOP_AT (epoch): no new game after it.
cd "$CODE"
IFS="|" read -ra NET <<< "$NETS"
FIRST=${FIRST:?}; COUNT=${COUNT:?}; PAR=${PAR:?}; REPS=${REPS:?}
mkdir -p "$OUT"
export MCTS_NET="${NET[0]}" MCTS_NET_B="${NET[1]}" MCTS_NET_C="${NET[2]:-}" MCTS_NET_D="${NET[3]:-}"
export MCTS_THREADS=1 MCTS_PUCT=1.0 MCTS_OPPONENTS=7 NUMBA_NUM_THREADS=1 PYTHONPATH="$CODE"
export K=${#NET[@]} REPS OUT PY STOP_AT=${STOP_AT:-9999999999} EXTRA=${EXTRA:-}
seq $FIRST $((FIRST + COUNT - 1)) | xargs -P $PAR -I{} bash -c '
  s={}; [ -s "$OUT/seed_$s.json" ] && exit 0; [ $(date +%s) -lt $STOP_AT ] || exit 0
  all=(agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play_c agents.mcts.play:play_d)
  seats=(); for r in $(seq $REPS); do seats+=("${all[@]:0:K}"); done
  while [ ${#seats[@]} -lt 17 ]; do seats+=(agents.greedy_space.play:play); done
  k=$((s % 17)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  nice -n 5 "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed $s --stop-sealed --timeout 1 $EXTRA --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1'
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT"
