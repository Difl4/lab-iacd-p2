#!/bin/bash
# run5 (desktop side): two paired loop arms warm-started from the same net (run4's best), each with its own
# self-play, trainer and promotion gate. The arms differ only in ARGS_A / ARGS_B (self-play options, e.g. the
# Dirichlet alpha). Fresh games only (the net already learned run4's). Seeds: arm a 600000000+, arm b 700000000+.
#   run5_launch.sh RUN START.pt "ARGS_A" "ARGS_B" "TRAIN_ARGS" [CPU_SP_A CPU_SP_B CPU_TR_A CPU_TR_B CPU_PR_A CPU_PR_B]
#   env CPUW_A / CPUW_B: CPU self-play workers per arm, one per CPU set, e.g. CPUW_A="0,10 1,11 2,12" (2 threads
#     each, no GPU, --parallel 16, games_c<j>, seed arm + (j+1)*10000000; measured ~50 games/h per 2 laptop cores)
#   env SMOKE=1: tiny settings (12x12, 2 riders, 16 games, 4 sims, publish 20, train 60 steps), run in the foreground
cd ~/lab-iacd-data/az
P=~/leafbench/gpuenv/bin/python
RUN=$1; START=$2; ARGS_A=$3; ARGS_B=$4; TRAIN=$5
CPUS=(${6:-4} ${7:-5} ${8:-16} ${9:-17} ${10:-6} ${11:-7})
NET="--channels 32 --blocks 4 --gpool"
if [ -n "$SMOKE" ]; then
  SP="--size 12 --riders 2 --sims 4 --full-sims 8 --full-frac 0.25 --parallel 8 --games 16 --report 8"
  TR="--publish 20 --min-games 8 --batch 32"; PR="--every 1 --seeds 2 --sims 4 --size 12 --riders 2 --once"
else
  SP="--sims 32 --full-sims 192 --full-frac 0.25 --parallel 128 --games 100000000 --report 64"
  TR="--hours 48"; PR="--every 20 --seeds 40 --sims 64"
fi
mkdir -p $RUN
# the start net's version and step: the trainer resumes from them; the gate's first candidate is version + 20
read V0 S0 < <($P -c "import torch; d = torch.load('$START', weights_only=False, map_location='cpu'); print(d['version'], d['step'])")
[ -n "$SMOKE" ] && TR="$TR --steps $((S0 + 60))"
echo "start=$START a=[$ARGS_A] b=[$ARGS_B] train=[$TRAIN] smoke=${SMOKE:-0}" >> $RUN/args.txt
k=0
for arm in a b; do
  d=$RUN/$arm; mkdir -p $d/nets
  [ -e $d/best.pt ] || cp $START $d/best.pt
  [ -e $d/net.pt ] || cp $START $d/net.pt
  [ -e $d/best.json ] || { cp $START $d/nets/v$(printf %04d $V0).pt; echo "{\"version\": $V0}" > $d/best.json; }
  [ $arm = a ] && X=$ARGS_A || X=$ARGS_B
  seed=$([ $arm = a ] && echo 600000000 || echo 700000000)
  sp="$P selfplay.py $d/games_d0 --net $d/best.pt $NET $SP $X --seed $seed"
  [ $arm = a ] && W=($CPUW_A) || W=($CPUW_B)
  cdirs=$(for j in "${!W[@]}"; do echo -n " $d/games_c$j"; done)
  tr="$P train.py $d $d/net.pt $d/games_d0 $d/games_l0$cdirs $NET $TR $TRAIN"
  pr="$P promote.py $d $PR"
  for j in "${!W[@]}"; do
    cw="$P selfplay.py $d/games_c$j --cpu --net $d/best.pt $NET ${SP/--parallel 128/--parallel 16} $X --seed $((seed + (j + 1) * 10000000))"
    if [ -n "$SMOKE" ]; then
      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 taskset -c ${W[$j]} $cw > $d/sp_c$j.log 2>&1 || { echo "SMOKE FAILED cpu worker $d $j"; exit 1; }
    else
      (CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 setsid nohup taskset -c ${W[$j]} $cw > $d/sp_c$j.log 2>&1 < /dev/null &)
    fi
  done
  if [ -n "$SMOKE" ]; then
    $sp > $d/sp_d0.log 2>&1 && $tr > $d/train.out 2>&1 && $pr > $d/promote.out 2>&1 || { echo "SMOKE FAILED in $d"; exit 1; }
  else
    (setsid nohup taskset -c ${CPUS[$k]} $sp > $d/sp_d0.log 2>&1 < /dev/null &)
    (setsid nohup taskset -c ${CPUS[$((k + 2))]} $tr > $d/train.out 2>&1 < /dev/null &)
    (setsid nohup taskset -c ${CPUS[$((k + 4))]} $pr > $d/promote.out 2>&1 < /dev/null &)
  fi
  k=$((k + 1))
done
exit 0
