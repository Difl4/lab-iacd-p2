#!/bin/bash
# run6 laptop self-play: a third self-play process for the main loop on the laptop GPU.
# Every 2 minutes: copy the desktop's best.pt here (rsync renames into place, selfplay.py reloads on a new mtime)
# and push finished games (never the .part files) into the desktop's games_d1, which the trainer already reads.
# Pushing starts only once run6/games_l0.push exists: create it after checking the first laptop games by hand.
#   bash run6_laptop_sp.sh            (run as the laptop unit lab-night-run6-sp-l0)
cd ~/lab-iacd-data/az; R=run6; mkdir -p $R/games_l0
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
rsync -a desktop:lab-iacd-data/az/$R/best.pt $R/best_l.pt || exit 1
"$PY" selfplay.py $R/games_l0 --net $R/best_l.pt --sims 32 --full-sims 192 --full-frac 0.25 --games 100000000 \
  --report 64 --dir-alpha 4 --parallel 128 --seed 1100000000 > $R/sp_l0.log 2>&1 &
SP=$!
trap 'kill $SP' EXIT
while kill -0 $SP 2>/dev/null; do
  sleep 120
  rsync -a desktop:lab-iacd-data/az/$R/best.pt $R/best_l.pt
  [ -e $R/games_l0.push ] && rsync -a --exclude '.*.part' $R/games_l0/ desktop:lab-iacd-data/az/$R/games_d1/
done
