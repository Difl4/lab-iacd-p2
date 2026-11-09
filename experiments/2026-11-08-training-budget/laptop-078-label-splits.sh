# which split of a full search makes the best label: 1x1600, 2x800, 4x400, 8x200 (same cost), 4x800, 4x1600
cd "/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2"
MCTS_NET="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/agents/mcts/weights/net1.npz" PYTHONPATH="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2:$HOME/leafbench" NUMBA_NUM_THREADS=1 nice -10 .venv/bin/python $HOME/leafbench/splits.py \
  /home/tiago/lab-iacd-data/positions_opening.pkl /home/tiago/lab-iacd-data/label_splits.jsonl --workers 14
