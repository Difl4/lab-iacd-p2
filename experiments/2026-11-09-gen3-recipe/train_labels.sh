# net1+labels: net1's data (loop pilot + gen_001 games) + the robust labels at 1 per 4; and net1-retrain (no labels)
set -e
cd ~/lab-iacd-work
PY=~/lab-iacd-p2-loop/.venv/bin/python
export PYTHONPATH=~/lab-iacd-work:~/leafbench NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=${THREADS:-4}
L=${L:-$HOME/leafbench/labels}; T=${T:-$HOME/leafbench/train}; N=${N:-$HOME/leafbench/nets}
SRC=${SRC:-"$HOME/lab-iacd-p2-loop/pilot $HOME/lab-iacd-p2-loop/loop/gen_001/games"}
mkdir -p $N
rm -rf $L && $PY ~/leafbench/labels_build.py $L --robust ~/leafbench/robust_gen1.jsonl ~/leafbench/robust_gen2.jsonl \
  --games ~/lab-iacd-p2-loop/loop/gen_001/games ~/lab-iacd-p2-loop/loop/gen_002/games \
  --net ~/lab-iacd-work/agents/mcts/weights/net1.npz --base ${BASE:-1223029} ${LIMIT:+--limit $LIMIT}
for arm in N1R N1L; do
  dir=$T/$arm; rm -rf $dir; mkdir -p $dir
  for d in $SRC; do for f in $d/seed_*.npz; do ln -s "$f" $dir/; done; done
  [ $arm = N1L ] && for f in $L/seed_*.npz; do ln -s "$f" $dir/; done
  echo "$arm: $(ls $dir | wc -l) files"
  nice -10 $PY -m agents.mcts.train.train --data $dir --crop 15 --hidden 256 128 --epochs ${EPOCHS:-5} \
    --policy-min-iterations 800 --save $N/$arm.npz
done
