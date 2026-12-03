"""Numba twin of `tron.standard.chambers`: same values, in one depth-first search per rider.

Nothing is built: when Tarjan's search closes a chamber, every chamber behind it is already closed and valued, so its
own value is computed there, from the stack of its cells."""

import numpy as np

from tron.optimized._jit import njit
from tron.optimized.features import nb_neighbour


@njit
def _neighbours(n):
    """The four cells around each cell."""
    near = np.empty((n * n, 4), np.int32)
    for r in range(n):
        for c in range(n):
            for k in range(4):
                nr, nc = nb_neighbour(r, c, k, n)
                near[r * n + c, k] = nr * n + nc
    return near


@njit
def nb_chamber_values(board, heads, alive):
    n = board.shape[0]
    riders = alive.shape[0]
    near = _neighbours(n)                            # cells as r * n + c from here on
    free = board.ravel() == 0
    dist = np.full(n * n, -1, np.int32)
    owner = np.full(n * n, -1, np.int8)
    queue = np.empty(n * n + riders, np.int32)
    tail = 0
    for i in range(riders):
        if alive[i]:
            v = np.int64(heads[i, 0]) * n + heads[i, 1]
            owner[v] = i if dist[v] == -1 else -2
            dist[v] = 0
            queue[tail] = v
            tail += 1
    head = 0
    while head < tail:
        v = np.int64(queue[head])
        head += 1
        d, o = dist[v] + 1, owner[v]
        for k in range(4):
            w = np.int64(near[v, k])
            if not free[w]:
                continue
            if dist[w] == -1:
                dist[w] = d
                owner[w] = o
                queue[tail] = w
                tail += 1
            elif dist[w] == d and owner[w] != o:
                owner[w] = -2

    work = (np.zeros(n * n, np.int32),               # disc: order of discovery from 1, 0 not seen (by any rider)
            np.empty(n * n, np.int32),               # low
            np.empty(n * n, np.int8),                # next direction to look at
            np.empty(n * n, np.int32),               # path from the head
            np.empty(n * n, np.int32),               # cells of the chambers still open
            np.empty(n * n, np.bool_),               # touches the battlefront
            np.empty(n * n, np.int32),               # value of the best chamber entered through the cell, 0 none
            np.empty(n * n, np.bool_))               # and whether that value is on the battlefront
    values = np.zeros(riders, np.int32)
    for i in range(riders):
        if alive[i]:
            v = np.int64(heads[i, 0]) * n + heads[i, 1]
            if owner[v] == i:
                values[i] = _rider_value(free, near, dist, owner, i, v, n, work)
    return values


@njit
def _rider_value(free, near, dist, owner, me, root, n, work):
    disc, low, look, path, cells, touches, below, below_front = work
    t = 1
    disc[root] = low[root] = t
    look[root] = 0
    touches[root] = False
    below[root] = 0
    below_front[root] = False
    path[0] = root
    depth, open_cells = 1, 0
    while True:
        v = np.int64(path[depth - 1])
        pushed = False
        for k in range(look[v], 4):
            w = np.int64(near[v, k])
            if owner[w] != me:
                if free[w] or dist[w] == 0:
                    touches[v] = True
            elif disc[w] == 0:
                look[v] = k + 1
                t += 1
                disc[w] = low[w] = t
                look[w] = 0
                touches[w] = False
                below[w] = 0
                below_front[w] = False
                path[depth] = w
                depth += 1
                cells[open_cells] = w
                open_cells += 1
                pushed = True
                break
            elif disc[w] < low[v]:                   # the parent too: it never lowers low[v] under disc[parent]
                low[v] = disc[w]
        if pushed:
            continue

        depth -= 1
        if depth == 0:
            return below[root]
        u = np.int64(path[depth - 1])
        if low[v] < disc[u]:
            low[u] = min(low[u], low[v])
            continue
        # the chamber entered through u is closed: its cells are on top of the stack, down to v
        first, even, front = open_cells, 0, False
        while True:
            first -= 1
            w = np.int64(cells[first])
            if (w // n + w % n) % 2 == 0:
                even += 1
            if touches[w]:
                front = True
            if w == v:
                break
        count = open_cells - first
        own = min(count, 2 * min(even, count - even) + 1)
        best, best_front = own, front                              # staying
        for p in range(first, open_cells):                         # going on
            w = cells[p]
            if below[w] > 0:
                f = below_front[w]
                x = below[w] + (dist[w] - dist[u] if f else own)
                if x > best or (x == best and f):
                    best, best_front = x, f
        open_cells = first
        if best > below[u] or (best == below[u] and best_front):
            below[u], below_front[u] = best, best_front
