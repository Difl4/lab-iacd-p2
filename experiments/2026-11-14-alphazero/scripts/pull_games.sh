#!/bin/bash
# Copies a run's self-play games (default run4) from the desktop to the laptop every 2 minutes (for laptop trainers).
cd ~/lab-iacd-data/az; RUN=${1:-run4}
while true; do
  for d in games_d0 games_d1; do mkdir -p $RUN/$d; rsync -a --exclude '.*.part' desktop:lab-iacd-data/az/$RUN/$d/ $RUN/$d/ 2>/dev/null; done
  sleep 120
done
