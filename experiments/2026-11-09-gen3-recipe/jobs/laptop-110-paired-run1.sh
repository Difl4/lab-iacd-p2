# paired run 1 (the budget question): nets A, H1, H2, H3 x4 seats + 1 greedy, 1 s, one core per seat, open game only
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
N=${NETS:-$HOME/lab-iacd-data/nets}
OUT=${OUT:-$HOME/lab-iacd-data/paired1}
FIRST=${FIRST:-9600000}; COUNT=${COUNT:-28}; PAR=${PAR:-14}
mkdir -p "$OUT"
export MCTS_NET="$N/A.npz" MCTS_NET_B="$N/H1.npz" MCTS_NET_C="$N/H2.npz" MCTS_NET_D="$N/H3.npz" MCTS_THREADS=1 MCTS_PUCT=1.0 MCTS_OPPONENTS=7
export PYTHONPATH="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1
seq $FIRST $((FIRST + COUNT - 1)) | xargs -P $PAR -I{} bash -c '
  s={}; [ -s "'"$OUT"'/seed_$s.json" ] && exit 0
  base=(agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play_c agents.mcts.play:play_d)
  seats=(); for r in 0 1 2 3; do seats+=("${base[@]}"); done; seats+=(agents.greedy_space.play:play)
  k=$((s % 17)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  nice -n 5 .venv/bin/python -m tron.evaluate "${seats[@]}" --games 1 --seed $s --stop-sealed --timeout 1 ${EXTRA:-} --out "'"$OUT"'/seed_$s.json" > "'"$OUT"'/seed_$s.txt" 2>&1'
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games"
