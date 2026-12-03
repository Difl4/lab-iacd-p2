"""The tournament's gain-origin measure (tournament_2026-11-30/conversion: cells gained before the seal from rivals still
open at the seal) on converted arena games (arena_convert.py arrays), per seat name: for each rider with a seal at S > W,
its Voronoi C at S - W (BFS around walls, nearest living rider), its sealed region at S, and the gained cells (in its
region at S, in another rider's Voronoi at S - W) by that rider's state at S: still open, sealed off elsewhere, dead.
Shares of the rider's own Voronoi at S - W, as in the tournament analysis.
usage: gain_arena.py ROOTCNN_DIR [W 60]"""
import collections, glob, json, os, sys
import numpy as np
from tron.optimized.fill import nb_isolated, nb_region
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value_data import futures

D = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 60
meta = json.load(open(f"{D}/meta.json"))


def bfs(b, srcs, n):
    d = np.full((n, n), 1 << 20, np.int32); q = list(srcs)
    for r, c in srcs:
        d[r, c] = 0
    k = 0
    while k < len(q):
        r, c = q[k]; k += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = (r + dr) % n, (c + dc) % n
            if not b[rr, cc] and d[rr, cc] > d[r, c] + 1:
                d[rr, cc] = d[r, c] + 1; q.append((rr, cc))
    return d


out = collections.defaultdict(list)
for gid, m in meta.items():
    g = np.load(f"{D}/{gid}.npz"); H, Dh, A, laid = g["heads"], g["heading"], g["alive"], g["laid"]
    n = laid.shape[0]; R = A.shape[1]
    seal, share, dead = futures(H, Dh, A, laid)
    for i in range(R):
        S = int(seal[i])
        if S <= W:
            continue
        t0 = S - W
        b0 = ((laid >= 0) & (laid <= t0)).astype(np.uint8); live0 = np.flatnonzero(A[t0])
        dist = np.stack([bfs(b0, [tuple(H[t0, j])], n) for j in live0])
        best = dist.min(0); owner = np.where((dist == best).sum(0) > 1, -2, live0[dist.argmin(0)])
        owner = np.where((best >= (1 << 20)) | (b0 != 0), -1, owner)
        C = owner == i; V0 = max(1, int(C.sum()))
        bS = ((laid >= 0) & (laid <= S)).astype(np.uint8); hS = H[S].astype(np.int32); aS = A[S].copy()
        reg = np.asarray(nb_region(bS, hS[i, 0], hS[i, 1]), bool)
        gained = reg & (owner >= 0) & (owner != i)
        fo = fs = fd = 0.0
        for j in np.unique(owner[gained]):
            c = int((gained & (owner == j)).sum()) / V0
            if not aS[j]:
                fd += c
            elif nb_isolated(bS, hS, aS, int(j)):
                fs += c
            else:
                fo += c
        out[m["seats"][i]].append((fo, fs, fd, V0, S))
for name, v in sorted(out.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    v = np.array(v)
    print(f"{name.split(':')[-1] if name.startswith('seats_stack') else name:34s} n {len(v):3d}  from open {v[:, 0].mean():.3f} +- {1.96 * v[:, 0].std() / len(v) ** .5:.3f}"
          f"  from sealed {v[:, 1].mean():.3f}  from dead {v[:, 2].mean():.3f}  V0 {v[:, 3].mean():.0f}  seal turn {v[:, 4].mean():.0f}")
