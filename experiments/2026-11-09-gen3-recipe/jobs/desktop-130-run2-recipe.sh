# RUN 2 desktop share, 24 games; laptop plays 9800000+ (boards + weak riders, and net1 as an anchor): A, A+mix, W, net1 x4 each + 1 greedy, 1 s, one core per seat
N=~/leafbench/nets
CODE=~/lab-iacd-work PY=~/lab-iacd-tournament/.venv/bin/python NETS="$N/A.npz|$N/AMIX.npz|$N/W.npz|$HOME/lab-iacd-work/agents/mcts/weights/net1.npz" \
  REPS=4 OUT=${OUT:-$HOME/leafbench/paired2} FIRST=${FIRST:-9800100} COUNT=${COUNT:-24} PAR=${PAR:-16} bash ~/leafbench/paired.sh
