# RUN 3 (the labels question, Tiago's idea): net1, net1-retrain (same data, no labels), net1+labels x5 + 2 greedy, 1 s; 40 games
until [ -s ~/leafbench/nets/N1L.npz ]; do sleep 60; done
CODE=~/lab-iacd-work PY=~/lab-iacd-tournament/.venv/bin/python NETS="$HOME/lab-iacd-work/agents/mcts/weights/net1.npz|$HOME/leafbench/nets/N1R.npz|$HOME/leafbench/nets/N1L.npz" \
  REPS=5 OUT=${OUT:-$HOME/leafbench/paired3} FIRST=${FIRST:-9700100} COUNT=${COUNT:-40} PAR=${PAR:-16} bash ~/leafbench/paired.sh
