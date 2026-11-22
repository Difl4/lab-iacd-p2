# Overnight (21 Nov): when the label queue has all SHARDS, fit the gate (k_fit.py) into kgate.npz, play one short
# smoke game with the learned seat, then the games: learned vs the sharp-opening schedule vs fixed 0.5 vs play_node.
#   CODE=repo PY=python LABELS=dir SHARDS=60 GAMES=dir FIRST=seed PAR=20 bash night_chain.sh
cd "$CODE"; E=experiments/2026-11-20-root-prior; A=experiments.2026-11-20-root-prior.agent
while [ "$(ls "$LABELS"/shard_*.npz 2>/dev/null | wc -l)" -lt "$SHARDS" ]; do sleep 120; done
PYTHONPATH="$CODE" "$PY" $E/k_fit.py "$LABELS"/shard_*.npz --out $E/kgate.npz > "$LABELS/fit.txt" 2>&1 || exit 1
rm -rf "$GAMES.smoke"
CODE="$CODE" PY="$PY" OUT="$GAMES.smoke" FIRST=1 COUNT=1 PAR=1 MAXT=30 ARMS="$A:play_learned $A:play_k05" \
  bash $E/paired_arms.sh > /dev/null 2>&1
grep -q '"rank"' "$GAMES.smoke/seed_1.json" 2>/dev/null || { echo "smoke game failed" >> "$LABELS/fit.txt"; exit 1; }
CODE="$CODE" PY="$PY" OUT="$GAMES" FIRST="$FIRST" COUNT=800 PAR="$PAR" \
  ARMS="$A:play_learned $A:play_s15_05 $A:play_k05 $A:play_node" bash $E/paired_arms.sh
