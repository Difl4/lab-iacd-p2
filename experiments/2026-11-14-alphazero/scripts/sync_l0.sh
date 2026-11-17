#!/bin/bash
# Laptop <-> desktop for the AZ pilot: the laptop's games to the desktop trainer, the newest net back. Every 60 s.
cd ~/lab-iacd-data/az; RUN=${1:-run1}; NET=${2:-net.pt}
while true; do
  rsync -a --exclude '.*.part' $RUN/games_l0/ desktop:lab-iacd-data/az/$RUN/games_l0/ 2>/dev/null
  rsync -a desktop:lab-iacd-data/az/$RUN/$NET $RUN/$NET 2>/dev/null
  sleep 60
done
