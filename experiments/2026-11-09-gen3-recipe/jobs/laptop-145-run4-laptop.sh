# RUN 4 (which model generates gen 3): net1 / N1R / N1L / N1LT x4 + 1 greedy, 1 s, one core per seat; laptop seeds 9900000+, desktop 9900100+
REPO="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"; N=$HOME/lab-iacd-data/nets
CODE="$REPO" PY="$REPO/.venv/bin/python" NETS="$REPO/agents/mcts/weights/net1.npz|$N/N1R.npz|$N/N1L.npz|$N/N1LT.npz" \
  REPS=4 OUT=${OUT:-$HOME/lab-iacd-data/paired4} FIRST=${FIRST:-9900000} COUNT=${COUNT:-24} PAR=${PAR:-14} \
  systemd-inhibit --what=sleep --mode=block --who="lab-iacd run 4" --why="paired games" bash $HOME/lab-iacd-data/paired.sh
