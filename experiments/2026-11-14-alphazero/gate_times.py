"""Move times and incidents per agent over a gate's stored games (DIR/seed_*.json): check these before reading a
timed gate's score (an overloaded machine makes moves late and the score meaningless).

    python gate_times.py DIR
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T, I, M = defaultdict(list), defaultdict(int), defaultdict(int)
files = sorted(Path(sys.argv[1]).glob("seed_*.json"))
for f in files:
    d = json.load(open(f))
    for name, r in zip(d["lineup"], d["results"][0]):
        T[name] += list(r["times"]); I[name] += len(r["incidents"]) if isinstance(r["incidents"], list) else int(r["incidents"])
        M[name] += len(r["times"])
print(f"{len(files)} games")
for k in T:
    t = np.array(T[k], float)
    print(f"{k}: moves {M[k]}, median {np.median(t):.3f} s, p99 {np.percentile(t, 99):.3f}, max {t.max():.3f}, "
          f"incidents/move {I[k] / max(M[k], 1):.4f}")
