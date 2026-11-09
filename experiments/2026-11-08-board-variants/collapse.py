"""Collapse frequency: a rider's Voronoi cells at turn t+k at most half of turn t's, or the rider dead by t+k.
Rows from leafbench (every 10 turns, every living rider). A row counts only if the game reached t+k."""
import sys, numpy as np
d = dict(np.load(sys.argv[1]))
seed, turn, rider, cells, alive = (d[k].astype(np.int64) for k in ("seed", "turn", "rider", "cells", "alive"))
key = {(s, t, r): c for s, t, r, c in zip(seed, turn, rider, cells)}
last = {}
for s, t in zip(seed, turn): last[s] = max(last.get(s, 0), t)
print("| riders alive at t | rows | k = 10: collapsed | of which died | k = 30: collapsed | of which died |\n|---|---|---|---|---|---|")
for lo, hi in ((15, 17), (10, 14), (5, 9), (2, 4), (2, 17)):
    out = []
    for k in (10, 30):
        n = col = died = 0
        for s, t, r, c, a in zip(seed, turn, rider, cells, alive):
            if not lo <= a <= hi or t + k > last[s] or c == 0: continue
            n += 1
            later = key.get((s, t + k, r))
            if later is None: col += 1; died += 1
            elif later <= c / 2: col += 1
        out.append((n, col, died))
    (n, c1, d1), (_, c3, d3) = out
    label = "all" if (lo, hi) == (2, 17) else f"{lo}–{hi}"
    print(f"| {label} | {n} | {c1 / n:.1%} | {d1 / max(c1, 1):.0%} | {c3 / out[1][0]:.1%} | {d3 / max(c3, 1):.0%} |")
