"""Cost per search iteration of each option (README, section 2), on a 12 Nov staff game position at turns 60 and 150.
Run from the repository root: python experiments/2026-11-17-kept-space/cost.py"""
import sys, time
import numpy as np
sys.path.insert(0, '.')
from tron import archive
from tron.standard.rules import step
import agents.mcts.play as P
rows = [r for r in archive.query() if r['source']=='weekly/2026-11-12']
r = rows[0]; g = archive.load(r['id']); me = r['seats'].index('the-gummy-bears')
def position(T):
    moves, starts, n = g['moves'], g['starts'], g['size']; R = starts.shape[0]
    b = np.zeros((n, n), np.uint8); heads = starts[:, :2].astype(np.int32).copy(); hd = starts[:, 2].astype(np.int8).copy()
    for i in range(R): b[heads[i,0], heads[i,1]] = 1
    al = np.ones(R, np.bool_); death = np.full(R, -1, np.int32); turn = 0
    for t in range(T): turn = step(b, heads, hd, al, death, turn, moves[t].astype(np.int32))
    order = [me] + [i for i in range(R) if i != me and al[i]]
    return b, heads[order].copy(), hd[order].copy(), al[order].copy()
wn = P.net("MCTS_NET"); st = P.straight("MCTS_NET")
for T in (60, 150):
    b, h, hg, a = position(T)
    prev = np.zeros(len(a), np.int32)
    for name, kn in [("off", P.KNOBS_OFF), ("life", dict(P.KNOBS_OFF, leaf=1)), ("hostile 1:0.5", dict(P.KNOBS_OFF, hostile_k=1, hostile_p=0.5)),
                     ("hostile 2:0.5", dict(P.KNOBS_OFF, hostile_k=2, hostile_p=0.5)),
                     ("rollout 8", dict(P.KNOBS_OFF, rollout=8)), ("rollout 16", dict(P.KNOBS_OFF, rollout=16))]:
        tree = P._fresh_forest(1)
        P._search(tree, b, h, hg, a, 50, wn, None, st, prev, options=kn)
        tree = P._fresh_forest(1)
        t0 = time.perf_counter()
        P._search(tree, b, h, hg, a, 2000, wn, None, st, prev, options=kn)
        dt = time.perf_counter() - t0
        child, visits = tree[0], tree[1]
        depth = []
        for p in range(child.shape[0]):
            u, d = 0, 0
            while True:
                cs = [child[p, u, x] for x in range(3) if child[p, u, x] >= 0]
                if not cs: break
                u = max(cs, key=lambda c: visits[p, c]); d += 1
            depth.append(d)
        print(f"turn {T} {name:14s} {dt / 2000 * 1e6 / 1:7.1f} µs per iteration per tree (all {child.shape[0]} trees in parallel), PV depth {np.median(depth):.0f}")
