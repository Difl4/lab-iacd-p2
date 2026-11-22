# The label shards (k_labels.py) on cores as the games on them finish (21 Nov): OUT_GAMES/.closed stops new games;
# a shard starts while running games + running shards < SLOTS. Running = a game's .txt without its .json, a shard's
# .started without its .npz (no process matching).
#   CODE=repo PY=python OUT_GAMES=dir OUT=dir SHARDS=60 SLOTS=20 bash queue_labels.sh
cd "$CODE"; mkdir -p "$OUT"; touch "$OUT_GAMES/.closed"
export PYTHONPATH="$CODE" MCTS_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
running() {
  local g=0 l=0 f
  for f in "$OUT_GAMES"/seed_*.txt; do [ -e "$f" ] && [ ! -s "${f%.txt}.json" ] && g=$((g + 1)); done
  for f in "$OUT"/shard_*.started; do [ -e "$f" ] && [ ! -s "${f%.started}.npz" ] && l=$((l + 1)); done
  echo $((g + l))
}
for i in $(seq 0 $((SHARDS - 1))); do
  [ -s "$OUT/shard_$i.npz" ] && continue
  while [ "$(running)" -ge "$SLOTS" ]; do sleep 30; done
  touch "$OUT/shard_$i.started"
  nice -n 5 "$PY" experiments/2026-11-20-root-prior/k_labels.py "$OUT/shard_$i.npz" --half B --shard "$i/$SHARDS" \
    --budgets 1200 4800 19200 --seeds 2 > "$OUT/shard_$i.log" 2>&1 &
done
wait
echo "$(ls "$OUT"/shard_*.npz | wc -l) of $SHARDS shards"
