# offline scores of every net (300 opening positions), the blunder bank for the label nets, then the laptop's share
# of RUN 3 (net1 / net1-retrain / net1+labels x5 + 2 greedy), no new game after 07:30, all killed by 09:20
REPO="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"; S="$HOME/leafbench"
D=${D:-$HOME/lab-iacd-data}; N=$HOME/lab-iacd-data/nets; NET1="$REPO/agents/mcts/weights/net1.npz"
cd "$REPO"; export PYTHONPATH="$REPO" NUMBA_NUM_THREADS=1
for k in $(seq 20); do rsync -a --partial --timeout=60 desktop:lab-iacd-p2-loop/loop/gen_001/games/ $HOME/lab-iacd-data/loop_gen1/ && break; sleep 30; done
nice -10 .venv/bin/python $S/score_nets.py $HOME/lab-iacd-data/positions_opening.pkl $D/score_nets.jsonl --workers 8 ${LIMIT:+--limit $LIMIT} --iterations ${ITER:-1600} \
  --nets net1="$NET1" N1R=$N/N1R.npz N1L=$N/N1L.npz A=$N/A.npz H1=$N/H1.npz H2=$N/H2.npz H3=$N/H3.npz AMIX=$N/AMIX.npz W=$N/W.npz
.venv/bin/python $S/score_nets.py --summary $D/score_nets.jsonl --refs knee=$HOME/lab-iacd-data/budget_knee.jsonl \
  plain=$HOME/lab-iacd-data/budget_plain50k.jsonl compet=$HOME/lab-iacd-data/budget_compet.jsonl > $D/score_nets.txt
cat $D/score_nets.txt
nice -10 .venv/bin/python $S/blunder.py $D/blunder_labels.jsonl --robust $HOME/lab-iacd-data/robust_gen1.jsonl $HOME/lab-iacd-data/robust_gen2.jsonl \
  --games $HOME/lab-iacd-data/loop_gen1 $HOME/lab-iacd-data/desktop_gen2 --workers 8 ${LIMIT:+--limit $LIMIT} \
  --nets net1="$NET1" N1R=$N/N1R.npz N1L=$N/N1L.npz
CODE="$REPO" PY="$REPO/.venv/bin/python" NETS="$NET1|$N/N1R.npz|$N/N1L.npz" REPS=5 OUT=$D/paired3 FIRST=9700000 \
  COUNT=${COUNT:-8} PAR=${COUNT:-8} STOP_AT=${STOP_AT:-$(date -d "07:30" +%s)} timeout ${KILL:-$(( $(date -d "09:20" +%s) - $(date +%s) ))} bash $S/paired.sh
