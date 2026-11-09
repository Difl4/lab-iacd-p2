"""Opening features (positions with >= 15 riders alive) and an upper reference: the Voronoi count 100 / 300
turns later, which a perfect territory forecast would know."""
import sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, str(Path(__file__).parent))
from leafbench import voronoi
from agents.mcts.train.board import replay
from tron.optimized.features import _neighbour, nb_territory

@njit
def reach(board, r0, c0, depth):
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    qr = np.empty(n * n, np.int32); qc = np.empty(n * n, np.int32)
    qr[0], qc[0] = r0, c0; dist[r0, c0] = 0; h, t = 0, 1; cnt = 0
    while h < t:
        r, c = qr[h], qc[h]; h += 1
        if dist[r, c] >= depth: continue
        for k in range(4):
            nr, nc = _neighbour(r, c, k, n)
            if not board[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1; qr[t], qc[t] = nr, nc; t += 1; cnt += 1
    return cnt

rows = []
for p in sorted(p for g in sys.argv[2:] for p in Path(g).glob("seed_*.npz")):
    with np.load(p) as d:
        moves, final = d["moves"], d["final_ranks"].astype(float)
    seed = int(p.stem.split("_")[1]); R = moves.shape[1]
    snaps = {}
    for turn, board, heads, heading, alive in replay(seed, moves, 128):
        if turn % 10 == 0:
            snaps[turn] = nb_territory(board, heads, alive).copy(), alive.copy()
        if turn % 10 or alive.sum() < 15:
            continue
        cnt = nb_territory(board, heads, alive)
        for i in range(R):
            if not alive[i]: continue
            dmin = 1e9; near = 0
            for j in range(R):
                if j == i or not alive[j]: continue
                dr = abs(int(heads[i, 0]) - int(heads[j, 0])); dc = abs(int(heads[i, 1]) - int(heads[j, 1]))
                dd = min(dr, 128 - dr) + min(dc, 128 - dc); dmin = min(dmin, dd); near += dd <= 16
            rows.append([seed, turn, i, final[i], cnt[i], dmin, near, reach(board, heads[i, 0], heads[i, 1], 4),
                         reach(board, heads[i, 0], heads[i, 1], 12)])
    # future territory (dead later -> 0)
    for r in rows:
        if r[0] != seed or len(r) > 9: continue
        for lag in (100, 300):
            s = snaps.get(int(r[1]) + lag)
            r.append(s[0][int(r[2])] if s is not None and s[1][int(r[2])] else 0.0)
a = np.asarray(rows, float)
np.save(sys.argv[1], a)
