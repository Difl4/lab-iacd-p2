import sys, numpy as np
a = np.load(sys.argv[1]); seed, turn, final = a[:, 0], a[:, 1], a[:, 3]
test = seed % 10 == 0
key = seed * 10000 + turn; order = np.argsort(key, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
def conc(f, mask):
    ag = tot = 0.0
    for g in groups:
        if not mask[g[0]]: continue
        x, y = f[g], final[g]; dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[None, :] - y[:, None]); m = dy != 0
        ag += ((dx == dy) & m).sum() + .5 * ((dx == 0) & m).sum(); tot += m.sum()
    return ag / tot
names = ["cells", "nearest head", "heads within 16", "reach 4", "reach 12", "cells in 100 turns", "cells in 300 turns"]
cols = [4, 5, 6, 7, 8, 9, 10]
for n_, c in zip(names, cols): print(f"{n_:20s} {conc(a[:, c], test):.4f}")
# learned: rank-normalise within position, linear
def rnorm(f):
    out = np.zeros_like(f)
    for g in groups: x = f[g]; out[g] = (x[:, None] > x[None, :]).sum(1) / max(1, len(g) - 1)
    return out
X = np.column_stack([np.ones(len(a))] + [rnorm(a[:, c]) for c in (4, 5, 6, 7, 8)] + [np.log1p(a[:, 4])])
y = 1 - (final - 1) / 16
w, *_ = np.linalg.lstsq(X[~test], y[~test], rcond=None)
print(f"{'learned (now-only)':20s} {conc(X @ w, test):.4f}   weights {np.round(w, 3)}")
