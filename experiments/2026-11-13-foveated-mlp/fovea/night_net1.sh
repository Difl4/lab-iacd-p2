#!/bin/bash
# A net1-like net on better labels (22 Nov night, Tiago: net1 is old, there may be margin): net1's exact shape (15x15
# window + alive count, 256-128) trained on search VALUES (tau .01, the MLP's recipe) instead of visits, on
#   W340  = the loop's 340 games        W340V = the same + the 252k varied positions
# 4 seeds each, the seed picked on refset half A (pick_seed.py), exported to net1's format with an exactness check,
# then searched in place of net1 by the current best (tune_net.py, refset half B, desktop CPUs 0-7). RULE (fixed
# before any result): the candidate with the larger pass difference goes to games iff its pass difference to net1
# > 0 AND its regret difference < 0; games = play_s15_05 vs play_s15_05_net, 8 trees pinned, desktop budget.
set -u
cd $HOME/lab-iacd-data/loop_table/code || exit 1
export PYTHONPATH=$PWD:$HOME/lab-iacd-data/fovea NUMBA_NUM_THREADS=1 FOVEA_LAYOUT=u4 OMP_NUM_THREADS=1 FOVEA_K=8
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
F=$HOME/lab-iacd-data/fovea; V=$HOME/lab-iacd-data/varied; O=$V/net1like; mkdir -p $O
DS=/home/tiago/lab-iacd-data/student_arena
for arm in W340:loop340 W340V:all; do
  name=${arm%%:*}; split=${arm##*:}
  n=$(wc -l < $V/split_$split/pool.txt)
  for s in 0 1 2 3; do
    [ -e $O/${name}_s$s.pt ] && continue
    "$PY" $F/fovea_train.py $O/${name}_s$s.json --games $n --passes 30 --split $V/split_$split --fdir $V/feat \
      --target value --tau 0.01 --seed $s 2>&1 | grep -v Warning | grep -E "^\{|Error" | cut -c1-160
  done
  best=$("$PY" $F/pick_seed.py $O/${name}_s?.pt 2>&1 | grep -v Warn | tee -a $O/pick.log | tail -1)
  echo "$name: picked $best"
  "$PY" $F/export_net1.py $best $O/$name.npz > $O/export_$name.log 2>&1 || { echo "export check FAILED for $name"; tail -3 $O/export_$name.log; exit 1; }
  grep "max |p_play" $O/export_$name.log
done
rsync -a $O/W340.npz $O/W340V.npz desktop:$DS/nets/ || exit 1
echo "refset search comparison on the desktop"
ssh desktop "systemd-run --user --unit lab-tune-net --working-directory=$DS/shared_opt/experiments/2026-11-20-root-prior --setenv=MCTS_THREADS=8 --setenv=NUMBA_NUM_THREADS=8 --setenv=OMP_NUM_THREADS=1 --setenv=MCTS_BUDGET_MODEL=$DS/shared_opt/experiments/2026-11-20-root-prior/budget_desktop.json --setenv=PYTHONPATH=$DS/shared_opt:$DS/shared_opt/experiments/2026-11-20-root-prior /bin/sh -c 'nice -n 5 taskset -c 0-7 /home/tiago/leafbench/gpuenv/bin/python tune_net.py $DS/tune_net.npz $DS/nets/W340.npz $DS/nets/W340V.npz --half B --seeds 2 > $DS/tune_net.log 2>&1'" || exit 1
sleep 30
while ssh desktop "systemctl --user is-active -q lab-tune-net"; do sleep 120; done
rsync -a desktop:$DS/tune_net.log $O/tune_net.log || exit 1
grep -v "Warn\|positions," $O/tune_net.log
pick=$(grep -E "^W340V?:" $O/tune_net.log | sed -E 's/^(W340V?):.*pass vs net1 ([-+][0-9.]+) .*regret vs net1 ([-+][0-9.]+) .*/\1 \2 \3/' | sort -k2 -g -r | head -1)
echo "best candidate (name, pass diff, regret diff): $pick"
read cand dp dr <<< "$pick"
if [ -n "$cand" ] && awk "BEGIN{exit !($dp > 0 && $dr < 0)}"; then
  echo "RULE MET: games $cand vs net1 (play_s15_05_net vs play_s15_05) on the desktop"
  ssh desktop "systemd-run --user --unit lab-tour-net --setenv=CODE=$DS/shared_opt --setenv=PY=/home/tiago/leafbench/gpuenv/bin/python --setenv=OUT=$DS/tournet_desktop --setenv=FIRST=9806000 --setenv=COUNT=100 --setenv=PAR=1 --setenv=THREADS=8 --setenv=NB_THREADS=8 --setenv=TIMEOUT=300 --setenv=CPUS=0-7 --setenv=BUDGET_MODEL=$DS/shared_opt/experiments/2026-11-20-root-prior/budget_desktop.json --setenv=S15_NET=$DS/nets/$cand.npz '--setenv=ARMS=experiments.2026-11-20-root-prior.agent:play_s15_05 experiments.2026-11-20-root-prior.agent:play_s15_05_net' /usr/bin/bash $DS/shared_opt/experiments/2026-11-20-root-prior/paired_arms.sh"
else
  echo "RULE NOT MET: no games; net1 stays"
fi
echo done
