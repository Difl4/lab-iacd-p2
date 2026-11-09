# N1LT: N1L's exact data (loop pilot + gen_001 games + the escape labels) + the trapper samples (trap_build.py)
set -e
cd ~/lab-iacd-work
PY=~/lab-iacd-p2-loop/.venv/bin/python
export PYTHONPATH=~/lab-iacd-work:~/leafbench NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=${THREADS:-4}
T=${T:-$HOME/leafbench/train}; N=${N:-$HOME/leafbench/nets}
dir=$T/N1LT; rm -rf $dir; mkdir -p $dir
for d in $HOME/lab-iacd-p2-loop/pilot $HOME/lab-iacd-p2-loop/loop/gen_001/games $HOME/leafbench/labels $HOME/leafbench/trap_labels; do
  for f in $d/seed_*.npz; do ln -s "$f" $dir/; done; done
echo "N1LT: $(ls $dir | wc -l) files"
nice -10 $PY -m agents.mcts.train.train --data $dir --crop 15 --hidden 256 128 --epochs ${EPOCHS:-5} \
  --policy-min-iterations 800 --save $N/N1LT.npz
