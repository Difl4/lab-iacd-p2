"""Collapse frequency from the p1data files (Voronoi every 10 turns): cells at t+k <= half of t, or dead by t+k.
    python collapse2.py DATA_DIR   -> per source and alive bucket; per agent for open games."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from deaths import short

B = ((15, 17), (10, 14), (5, 9), (2, 4))
acc = defaultdict(lambda: np.zeros(5))     # key -> rows, c10, d10, c30, d30
for p in sorted(Path(sys.argv[1]).glob("*.npz")):
    d = np.load(p)
    vor, alive = d["vor"], d["alive"]
    src = str(d["source"])
    agents = [short(a) for a in d["agents"]] if src == "open" else None
    T, R = alive.shape[0] - 1, alive.shape[1]
    cells = np.stack([[(v == i).sum() for i in range(R)] for v in vor])        # (K, R)
    for k0 in range(len(vor)):
        t = 10 * k0
        al = alive[t]
        if al.sum() < 2 or t + 30 > T:
            continue
        b = next(f"{lo}-{hi}" for lo, hi in B if lo <= al.sum() <= hi)
        for i in np.flatnonzero(al):
            out = []
            for k in (10, 30):
                dead = not alive[t + k, i]
                col = dead or cells[k0 + k // 10, i] <= cells[k0, i] / 2
                out += [col, col and dead]
            row = np.array([1, *out], float)
            acc[(src, b)] += row
            acc[(src, "all")] += row
            if agents:
                acc[("agent", agents[i])] += row
for key in sorted(acc, key=str):
    n, c10, d10, c30, d30 = acc[key]
    print(f"{key[0]} | {key[1]} | {int(n)} | {100*c10/n:.1f}% | {100*d10/max(c10,1):.0f}% | {100*c30/n:.1f}% | {100*d30/max(c30,1):.0f}%")
