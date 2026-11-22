# Paired 1 s games at 128 with 16 riders (the tournament's expected field), no filler seats: 8 seats per arm of two
# arms, rotated by seed; one core per game (MCTS_THREADS=1), open game only (--stop-sealed), moves saved.
#   CODE=repo PY=python OUT=dir FIRST=seed COUNT=n PAR=p A=module:fn B=module:fn bash paired16.sh
cd "$CODE"
mkdir -p "$OUT"
export MCTS_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$CODE" OUT PY A B MAXT=${MAXT:-2000}
seq "${FIRST:?}" $((FIRST + ${COUNT:?} - 1)) | xargs -P "${PAR:?}" -I{} bash -c '
  s={}; [ -s "$OUT/seed_$s.json" ] && exit 0
  seats=(); for r in 1 2 3 4 5 6 7 8; do seats+=("$A" "$B"); done
  k=$((s % 16)); seats=("${seats[@]:k}" "${seats[@]:0:k}")
  nice -n 5 "$PY" -m tron.evaluate "${seats[@]}" --games 1 --seed $s --stop-sealed --timeout 1 --max-turns $MAXT --workers 1 --out "$OUT/seed_$s.json" > "$OUT/seed_$s.txt" 2>&1'
echo "$(ls "$OUT"/seed_*.json 2>/dev/null | wc -l) games in $OUT"
