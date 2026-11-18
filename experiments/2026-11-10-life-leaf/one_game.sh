# One paired game for paired6.sh: seed $1, settings from the environment paired6.sh exports.
# SEATS (space-separated module:function) sets the 6 seats; default: 2 x play (A), 2 x play_b (B), 2 x greedy_space.
s=$1
[ -s "$OUT/seed_$s.json" ] && exit 0                 # already played: a run can be resumed
read -ra seats <<< "${SEATS:-agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play agents.mcts.play:play_b agents.greedy_space.play:play agents.greedy_space.play:play}"
k=$((s % ${#seats[@]})); seats=("${seats[@]:k}" "${seats[@]:0:k}")   # every seat order in turn
nice -n 5 "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed "$s" --stop-sealed --max-turns 3000 --timeout 1 \
  --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1
