"""The margin that closes the gap between the table's boards and the real ones (measure.py's parts), by depth, by
distance to the nearest opponent, by date and by nearest team; intervals resample whole games.
Run: python analyse.py part_*.npz   (DEPTHS="1 3 5 ..." sets the depths of the first lines)"""
import os
import sys

import numpy as np

parts = [np.load(p) for p in sys.argv[1:]]
cat = lambda k: np.concatenate([p[k] for p in parts])
K, D = int(parts[0]["K"]), int(parts[0]["D"])
real, sim, game, near = cat("real").astype(float), cat("sim"), cat("game"), cat("near")
team, date = cat("nearest_team"), np.array([g[:10] for g in cat("game")])
# territory with margin m: cells with gap > m; cum[..., j] = cells with gap > j - K - 1
tail = lambda h: h[..., ::-1].cumsum(-1)[..., ::-1]
R = real[:, :, K + 1:].sum(-1)                       # (positions, D+1)
S = tail(sim)                                         # S[..., K + m + 1] = cells with gap > m
ms = np.arange(-K - 1, K)
games = np.unique(game)
rng = np.random.default_rng(0)


def margin(idx, d):
    idx = idx[np.isfinite(S[idx, d, 0])]           # positions some line reaches at this depth
    if len(idx) == 0:
        return np.nan
    r = R[idx, d].sum()
    s = S[idx, d].sum(0)                              # decreasing in m
    j = np.searchsorted(-s, -r)                       # first m with s <= r
    if j == 0 or j >= len(s):
        return np.nan
    return ms[j - 1] + (s[j - 1] - r) / (s[j - 1] - s[j])


DEPTHS = tuple(int(d) for d in os.environ.get("DEPTHS", "1 2 3 5 7 10").split())


def report(label, mask, depths=DEPTHS):
    idx = np.flatnonzero(mask)
    gs = np.unique(game[idx])
    by = {g: idx[game[idx] == g] for g in gs}
    out = []
    for d in depths:
        m = margin(idx, d)
        bs = [margin(np.concatenate([by[g] for g in rng.choice(gs, len(gs))]), d) for _ in range(300)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        over = np.nanmean(S[idx, d, K + 1] - R[idx, d])
        out.append(f"d{d}: {m:+.2f} [{lo:+.2f},{hi:+.2f}] ({over:+.0f} cells)")
    print(f"{label:26s} n={len(idx):4d} g={len(gs):2d} | " + "  ".join(out))


print("margin in steps that makes the table's boards give us the real board's cells; (cells we overcount at margin 0)")
report("all", np.ones(len(R), bool))
for lo, hi in ((0, 10), (11, 20), (21, 40), (41, 999)):
    report(f"nearest opponent {lo}-{hi}", (near >= lo) & (near <= hi))
report("9-13 Nov", date <= "2026-11-13")
report("16-24 Nov", date >= "2026-11-16")
for t, c in zip(*np.unique(team, return_counts=True)):
    if c >= 150:
        report(f"nearest {t[:22]}", team == t, depths=(3, 5, 10))
