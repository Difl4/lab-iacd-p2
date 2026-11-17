#!/bin/bash
# Stage A evaluation: every arm's checkpoint V (default v0015) on the SAME positions: held-out 32x32 games
# (run4/games_l0: laptop self-play, never in the snapshot) and stored 128x128 games (zero-shot). One JSON per arm.
#   stageA/eval.sh OUTDIR [V] [ARMS...]
cd ~/lab-iacd-data/az
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
O=$1; V=${2:-v0015}; shift 2; mkdir -p stageA/eval
for arm in "$@"; do
  f=stageA/eval/${arm}_$V.json; [ -e $f ] && continue
  "$PY" xfer_check.py $O/$arm/nets/$V.pt --small run4/games_l0 --small-games 300 --turns 4 --big 150 --out $f > stageA/eval/${arm}_$V.log 2>&1
done
