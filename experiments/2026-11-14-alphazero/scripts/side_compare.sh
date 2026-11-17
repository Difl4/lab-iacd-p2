#!/bin/bash
# run4 target tuning: every EVERY versions, each variant of train_multi (run4/multi/<name>) against the control
# (ctrl: the main loop's targets) at the SAME version — same batches, same steps, only the targets differ —
# 20 seeds x 2 head to head. Results: run4/compare/; one line per comparison in run4/compare/summary.txt
# (a_minus_b < 0: the variant is better).
cd ~/lab-iacd-data/az
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
EVERY=${1:-20}
VARIANTS="q05 q10 vmix rpo"
mkdir -p run4/compare
while true; do
  for d in ctrl $VARIANTS; do
    mkdir -p run4/multi/$d/nets; rsync -a desktop:lab-iacd-data/az/run4/multi/$d/nets/ run4/multi/$d/nets/ 2>/dev/null
  done
  for k in $(seq $EVERY $EVERY 2000); do
    v=$(printf "v%04d" $k)
    [ -e run4/multi/ctrl/nets/$v.pt ] || break
    for s in $VARIANTS; do
      out=run4/compare/${s}_$v
      [ -e run4/multi/$s/nets/$v.pt ] && [ ! -e $out/result.json ] || continue
      "$PY" h2h.py run4/multi/$s/nets/$v.pt run4/multi/ctrl/nets/$v.pt $out --seeds 20 --first 8200000 > $out.log 2>&1
      echo "$s $v $(cut -c1-220 $out/result.json)" >> run4/compare/summary.txt
    done
  done
  sleep 120
done
