# RUN 4 desktop share (which model generates gen 3): net1 / N1R / N1L / N1LT x4 + 1 greedy, 1 s, one core per seat; 24 games, laptop plays 9900000+
N=~/leafbench/nets
CODE=~/lab-iacd-work PY=~/lab-iacd-tournament/.venv/bin/python NETS="$HOME/lab-iacd-work/agents/mcts/weights/net1.npz|$N/N1R.npz|$N/N1L.npz|$N/N1LT.npz" \
  REPS=4 OUT=${OUT:-$HOME/leafbench/paired4} FIRST=${FIRST:-9900100} COUNT=${COUNT:-24} PAR=${PAR:-16} bash ~/leafbench/paired.sh
