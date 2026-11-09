# arm W (weak riders question), laptop share: 16 games, per game 0-8 weak riders at 5-100, else arm A's settings
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
PYTHONPATH="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python $HOME/leafbench/arm_w.py 9540000 9540016 "$HOME/lab-iacd-data/exp/W" "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/agents/mcts/weights/net1.npz" --workers 14
