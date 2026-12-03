#!/bin/bash
# The realistic field: sessions of session_field.py, one per CPU (claims by lock). Env: CODE PY OUT TEST FIRST LEN
# SESSIONS CPUS FRACTION MAXT. Stop: touch $OUT/HALT.
HERE=$(dirname "$(readlink -f "$0")")
cd "${CODE:?}" || exit 1
for v in $(env | grep -o '^MCTS_[A-Z_]*'); do unset "$v"; done
mkdir -p "$OUT" "$OUT/tmp"
export MCTS_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MCTS_TRAIL_DEVICE=${DEVICE:-cuda} FIELD_FRACTION=${FRACTION:-0.25} FIELD_TMP=$OUT/tmp
export PYTHONPATH=$PWD:$HERE
worker() {
  local cpu=$1 k
  while [ ! -e "$OUT/HALT" ]; do
    exec 9> "$OUT/.claim"; flock 9; k=""
    for ((c = 0; c < SESSIONS; c++)); do [ -e "$OUT/session_$c.txt" ] || { k=$c; break; }; done
    [ -z "$k" ] && { flock -u 9; return; }
    : > "$OUT/session_$k.txt"; flock -u 9
    nice -n ${NICE:-5} taskset -c "$cpu" "$PY" "$HERE/session_field.py" --test "${TEST:?}" --out "$OUT" --first $((FIRST + k * LEN)) --games "$LEN" --max-turns "${MAXT:-2000}" > "$OUT/session_$k.txt" 2>&1 9>&-
  done
}
for cpu in $CPUS; do worker "$cpu" & done
wait
