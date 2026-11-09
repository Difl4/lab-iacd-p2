# RUN 2 laptop share (A, A+mix, W, net1 x4 + 1 greedy, 1 s, one core per seat), seeds 9800000+, desktop has 9800100+
REPO="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"; N=$HOME/lab-iacd-data/nets
CODE="$REPO" PY="$REPO/.venv/bin/python" NETS="$N/A.npz|$N/AMIX.npz|$N/W.npz|$REPO/agents/mcts/weights/net1.npz" \
  REPS=4 OUT=${OUT:-$HOME/lab-iacd-data/paired2} FIRST=${FIRST:-9800000} COUNT=${COUNT:-24} PAR=${PAR:-8} \
  systemd-inhibit --what=sleep --mode=block --who="lab-iacd run 2" --why="paired games" bash $HOME/lab-iacd-data/paired.sh
