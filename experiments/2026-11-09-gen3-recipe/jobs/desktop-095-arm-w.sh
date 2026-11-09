# arm W, desktop share: games 16-39
cd ~/lab-iacd-work
PYTHONPATH=~/lab-iacd-work NUMBA_NUM_THREADS=1 nice -10 ~/lab-iacd-tournament/.venv/bin/python ~/leafbench/arm_w.py 9540016 9540040 ~/leafbench/exp/W ~/lab-iacd-work/agents/mcts/weights/net1.npz --workers 18
