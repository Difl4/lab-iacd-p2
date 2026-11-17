#!/bin/bash
# run4 target tuning: every EVERY versions, each variant of train_multi ($RUN/$M/<name>) against the control
# (ctrl: the main loop's targets) at the SAME version — same batches, same steps, only the targets differ —
# 20 seeds x 2 head to head. Results: $C/; one line per comparison in $C/summary.txt
# (a_minus_b < 0: the variant is better).
cd ~/lab-iacd-data/az
PY="/home/tiago/Documents/Faculdade/Terceiro Ano/Laboratório de IA e CD/lab-iacd-p2/.venv/bin/python"
RUN=${RUN:-run4}; EVERY=${1:-20}; M=${2:-multi}; VARIANTS=${3:-"q05 q10 vmix rpo"}; C=$RUN/compare_$M
mkdir -p $C
while true; do
  for d in ctrl $VARIANTS; do
    mkdir -p $RUN/$M/$d/nets; [ "$M" = multi3 ] || rsync -a desktop:lab-iacd-data/az/$RUN/$M/$d/nets/ $RUN/$M/$d/nets/ 2>/dev/null
  done
  for k in $(seq $EVERY $EVERY 2000); do
    v=$(printf "v%04d" $k)
    [ -e $RUN/$M/ctrl/nets/$v.pt ] || break
    for s in $VARIANTS; do
      out=$C/${s}_$v
      [ -e $RUN/$M/$s/nets/$v.pt ] && [ ! -e $out/result.json ] || continue
      "$PY" h2h.py $RUN/$M/$s/nets/$v.pt $RUN/$M/ctrl/nets/$v.pt $out --seeds ${SEEDS:-20} --first 8200000 > $out.log 2>&1
      echo "$s $v $(cut -c1-220 $out/result.json)" >> $C/summary.txt
    done
  done
  sleep 120
done
