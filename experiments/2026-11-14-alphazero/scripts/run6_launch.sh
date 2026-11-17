#!/bin/bash
# run6: the AlphaZero loop on 32x32 with 4 riders and the multi-scale net (ms c64 d2), warm-started from Stage A,
# plus the future-position side arm (train_multi: ctrl vs fut15, same batches). Run ON THE DESKTOP after run4 stops:
#   bash run6_launch.sh INIT.pt
set -e
cd ~/lab-iacd-data/az
PY=~/leafbench/gpuenv/bin/python; INIT=$1; R=run6
[ -e "$INIT" ] && [ ! -e $R ] || { echo "need INIT and no $R yet"; exit 1; }
mkdir -p $R/nets $R/games_d0 $R/games_d1
cp "$INIT" $R/nets/v0000.pt; cp "$INIT" $R/best.pt; echo '{"version": 0}' > $R/best.json
cp run4/best.pt $R/anchor_run4.pt
echo "$(date -Is) run6 from $INIT; anchor run4/best.pt $(cat run4/best.json)" >> $R/args.txt
SP="--net $R/best.pt --sims 32 --full-sims 192 --full-frac 0.25 --games 100000000 --report 64 --dir-alpha 4 --parallel 128"
(setsid nohup taskset -c 4 $PY selfplay.py $R/games_d0 $SP --seed 1000000000 > $R/sp_d0.log 2>&1 < /dev/null &)
(setsid nohup taskset -c 5 $PY selfplay.py $R/games_d1 $SP --seed 1050000000 > $R/sp_d1.log 2>&1 < /dev/null &)
(setsid nohup taskset -c 16 $PY train.py $R $R/net.pt $R/games_d0 $R/games_d1 --init $R/nets/v0000.pt --own-weight 0.5 \
  --skip-forced --hours 96 > $R/train.out 2>&1 < /dev/null &)
(setsid nohup taskset -c 6 $PY promote.py $R --every 20 --seeds 40 --sims 64 --anchor $R/anchor_run4.pt --anchor-seeds 20 \
  > $R/promote.out 2>&1 < /dev/null &)
(setsid nohup taskset -c 14 $PY train_multi.py $R/multi_fut $R/games_d0 $R/games_d1 --init $R/nets/v0000.pt --hours 96 \
  --variants "ctrl=visits;own=0.5,fut15=visits;own=0.5;fut=0.15" > $R/multi_fut.out 2>&1 < /dev/null &)
sleep 30
for p in $(ps -o pid= -u $USER -o args= | awk -v r="$R/" 'index($0, r) && /python/ {print $1}'); do ps -o pid,etime,args -p $p | tail -1 | cut -c1-150; done
