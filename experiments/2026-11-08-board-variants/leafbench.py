"""Leaf-value candidates scored offline on the loop's stored games: how well does each predict the final ranking?

    python leafbench.py OUT.npz GAMES_DIR [GAMES_DIR ...] [--every 20]

Replays each game from its seed and moves; every `every` turns, for every living rider, computes territory
features from the whole board. Writes one row per (game, turn, rider). Scoring is in score.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from numba import njit

from agents.mcts.train.board import replay
from tron.optimized.features import _neighbour, nb_territory


@njit
def voronoi(board, heads, alive):
    """owner (n, n): nearest living head by BFS steps, -2 tie, -1 unreached/occupied; dist (n, n)."""
    n = board.shape[0]
    R = alive.shape[0]
    dist = np.full((n, n), -1, np.int32)
    owner = np.full((n, n), -1, np.int32)
    qr = np.empty(n * n + R, np.int32)
    qc = np.empty(n * n + R, np.int32)
    tail = 0
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            dist[r, c] = 0
            owner[r, c] = i if owner[r, c] == -1 else -2
            qr[tail] = r
            qc[tail] = c
            tail += 1
    head = 0
    while head < tail:
        r, c = qr[head], qc[head]
        head += 1
        d = dist[r, c] + 1
        o = owner[r, c]
        for k in range(4):
            nr, nc = _neighbour(r, c, k, n)
            if board[nr, nc]:
                continue
            if dist[nr, nc] == -1:
                dist[nr, nc] = d
                owner[nr, nc] = o
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
            elif dist[nr, nc] == d and owner[nr, nc] != o:
                owner[nr, nc] = -2
    for i in range(R):                      # heads are trails, not territory
        if alive[i]:
            owner[heads[i, 0], heads[i, 1]] = -1
    return owner, dist


@njit
def components(board):
    """label (n, n) of free-cell connected components (-1 occupied), and each component's size."""
    n = board.shape[0]
    label = np.full((n, n), -1, np.int32)
    sizes = np.zeros(n * n, np.int32)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    m = 0
    for r0 in range(n):
        for c0 in range(n):
            if board[r0, c0] or label[r0, c0] >= 0:
                continue
            label[r0, c0] = m
            qr[0], qc[0] = r0, c0
            h, t = 0, 1
            while h < t:
                r, c = qr[h], qc[h]
                h += 1
                for k in range(4):
                    nr, nc = _neighbour(r, c, k, n)
                    if not board[nr, nc] and label[nr, nc] < 0:
                        label[nr, nc] = m
                        qr[t], qc[t] = nr, nc
                        t += 1
            sizes[m] = t
            m += 1
    return label, sizes[:m]


@njit
def articulation_fill(board, owner, me, hr, hc):
    """Cells of my Voronoi region I could actually fill when it has bottlenecks (a1k0n's chamber idea, cheap
    form): DFS-tree of my region's cells from my head; at an articulation point the walk can enter only one
    of the subtrees it cuts off, so a subtree hanging off an articulation point counts only its largest
    branch. Computed as best(v) = 1 + sum(non-separated children) + max(separated children best)."""
    n = board.shape[0]
    N = n * n
    disc = np.full(N, -1, np.int32)
    low = np.zeros(N, np.int32)
    parent = np.full(N, -1, np.int32)
    order = np.empty(N, np.int32)
    stack = np.empty(N, np.int32)
    it = np.zeros(N, np.int8)
    # roots: free cells next to my head that are mine
    best_total = 0
    timer = 0
    sub = np.zeros(N, np.int64)   # best fill count of v's DFS subtree
    sep_max = np.zeros(N, np.int64)
    keep = np.zeros(N, np.int64)
    for k0 in range(4):
        sr, sc = _neighbour(hr, hc, k0, n)
        s = sr * n + sc
        if board[sr, sc] or owner[sr, sc] != me or disc[s] >= 0:
            continue
        top = 0
        stack[0] = s
        disc[s] = low[s] = timer
        order[timer] = s
        timer += 1
        start = timer - 1
        while top >= 0:
            v = stack[top]
            if it[v] < 4:
                k = it[v]
                it[v] += 1
                wr, wc = _neighbour(v // n, v % n, k, n)
                w = wr * n + wc
                if board[wr, wc] or owner[wr, wc] != me:
                    continue
                if disc[w] < 0:
                    parent[w] = v
                    disc[w] = low[w] = timer
                    order[timer] = w
                    timer += 1
                    top += 1
                    stack[top] = w
                elif w != parent[v]:
                    low[v] = min(low[v], disc[w])
            else:
                top -= 1
                p = parent[v]
                sub[v] = 1 + keep[v] + sep_max[v]
                if p >= 0:
                    low[p] = min(low[p], low[v])
                    if low[v] >= disc[p]:      # p separates v's subtree: enter it or not
                        sep_max[p] = max(sep_max[p], sub[v])
                    else:
                        keep[p] += sub[v]
        best_total = max(best_total, sub[s])
    return best_total


@njit
def rider_features(board, heads, alive, owner, label, sizes, me):
    n = board.shape[0]
    hr, hc = heads[me, 0], heads[me, 1]
    cells = 0
    edges = 0
    black = 0
    for r in range(n):
        for c in range(n):
            if owner[r, c] != me:
                continue
            cells += 1
            if (r + c) % 2 == 0:
                black += 1
            for k in (1, 2):
                nr, nc = _neighbour(r, c, k, n)
                if not board[nr, nc] and owner[nr, nc] == me:
                    edges += 1
    white = cells - black
    # head colour is (hr+hc)%2; a walk alternates colours, starting on the other colour
    first_black = (hr + hc) % 2 == 1
    a, b = (black, white) if first_black else (white, black)
    parity = min(a, b + 1) + min(b, a)   # cells a colour-alternating walk could visit at most
    # reachable component(s) next to my head
    space = 0
    seen = np.full(4, -1, np.int32)
    m = 0
    for k in range(4):
        nr, nc = _neighbour(hr, hc, k, n)
        lab = label[nr, nc]
        if lab < 0:
            continue
        new = True
        for q in range(m):
            if seen[q] == lab:
                new = False
        if new:
            seen[m] = lab
            m += 1
            space += sizes[lab]
    sharing = 0
    for j in range(alive.shape[0]):
        if j == me or not alive[j]:
            continue
        hit = False
        for k in range(4):
            nr, nc = _neighbour(heads[j, 0], heads[j, 1], k, n)
            lab = label[nr, nc]
            for q in range(m):
                if lab >= 0 and seen[q] == lab:
                    hit = True
        if hit:
            sharing += 1
    chamber = articulation_fill(board, owner, me, hr, hc)
    return cells, edges, parity, space, sharing, chamber


COLUMNS = ("seed", "turn", "rider", "alive", "final", "riders", "leaf_cells", "cells", "edges", "parity", "space",
           "sharing", "chamber")


def game_rows(path, every):
    with np.load(path) as d:
        moves, final = d["moves"], d["final_ranks"].astype(np.float64)
    seed = int(Path(path).stem.split("_")[1])
    R = moves.shape[1]
    rows = []
    for turn, board, heads, heading, alive in replay(seed, moves, 128):
        if turn % every:
            continue
        if alive.sum() < 2:
            break
        owner, _ = voronoi(board, heads, alive)
        label, sizes = components(board)
        counts = nb_territory(board, heads, alive)
        for i in range(R):
            if alive[i]:
                rows.append((seed, turn, i, int(alive.sum()), final[i], R, counts[i],
                             *rider_features(board, heads, alive, owner, label, sizes, i)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    paths = sorted(p for g in a.games for p in Path(g).glob("seed_*.npz"))
    if a.limit:
        paths = paths[:a.limit]
    rows = []
    for k, p in enumerate(paths):
        rows += game_rows(p, a.every)
        print(f"{k + 1}/{len(paths)} {p.name} rows {len(rows)}", file=sys.stderr, flush=True)
    arr = np.asarray(rows, np.float64)
    np.savez(a.out, **{c: arr[:, j] for j, c in enumerate(COLUMNS)})


if __name__ == "__main__":
    main()
