"""Numba twin of `tron.standard.fill`."""

import numpy as np

from submission.tron.encoding import DC, DR, TURN
from submission.tron.optimized._jit import njit


@njit
def nb_region(board, r, c):
    n = board.shape[0]
    seen = np.zeros((n, n), np.bool_)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    seen[r, c] = True
    qr[0] = r
    qc[0] = c
    head, tail = 0, 1
    while head < tail:
        cr, cc = qr[head], qc[head]
        head += 1
        for k in range(4):
            nr = (cr + DR[k]) % n
            nc = (cc + DC[k]) % n
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = True
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
    seen[r, c] = False
    return seen


@njit
def nb_isolated(board, heads, alive, me):
    n = board.shape[0]
    mask = nb_region(board, heads[me, 0], heads[me, 1])
    for i in range(alive.shape[0]):
        if i == me or not alive[i]:
            continue
        for k in range(4):
            if mask[(heads[i, 0] + DR[k]) % n, (heads[i, 1] + DC[k]) % n]:
                return False
    return True


@njit
def _colour_ub(count, even):
    return min(count, 2 * min(even, count - even) + 1)


@njit
def nb_usable(board, r, c):
    n = board.shape[0]
    mask = nb_region(board, r, c)
    m = 0
    for i in range(n):
        for j in range(n):
            if mask[i, j]:
                m += 1
    if m == 0:
        return 0
    size = m + 1
    head = m
    index = np.full((n, n), -1, np.int64)
    row = np.empty(size, np.int64)
    col = np.empty(size, np.int64)
    even = np.zeros(size, np.bool_)
    v = 0
    for i in range(n):                     # the same vertex numbering as np.nonzero: row-major
        for j in range(n):
            if mask[i, j]:
                index[i, j] = v
                row[v] = i
                col[v] = j
                v += 1
    index[r, c] = head
    row[head] = r
    col[head] = c
    count_even = 0
    for v in range(size):
        even[v] = (row[v] + col[v]) % 2 == 0
        if v < m and even[v]:
            count_even += 1
    adj = np.full((size, 4), -1, np.int64)
    deg = np.zeros(size, np.int64)
    for v in range(size):
        for k in range(4):
            w = index[(row[v] + DR[k]) % n, (col[v] + DC[k]) % n]
            if w >= 0:
                adj[v, deg[v]] = w
                deg[v] += 1

    # Tarjan's biconnected components, iterative; blocks stored flat (block_start, block_vertex)
    disc = np.full(size, -1, np.int64)
    low = np.zeros(size, np.int64)
    cut = np.zeros(size, np.bool_)
    parent = np.full(size, -1, np.int64)
    nxt = np.zeros(size, np.int64)
    stack = np.empty(size, np.int64)
    eu = np.empty(4 * size, np.int64)
    ev = np.empty(4 * size, np.int64)
    block_vertex = np.empty(4 * size, np.int64)
    block_start = np.zeros(size + 1, np.int64)
    stamp = np.full(size, -1, np.int64)
    n_blocks, n_bv, n_edges = 0, 0, 0
    disc[head] = 0
    low[head] = 0
    t = 1
    depth = 1
    stack[0] = head
    while depth > 0:
        v = stack[depth - 1]
        if nxt[v] < deg[v]:
            w = adj[v, nxt[v]]
            nxt[v] += 1
            if w == parent[v]:
                continue
            if disc[w] < 0:
                disc[w] = t
                low[w] = t
                t += 1
                parent[w] = v
                eu[n_edges] = v
                ev[n_edges] = w
                n_edges += 1
                stack[depth] = w
                depth += 1
            elif disc[w] < disc[v]:
                eu[n_edges] = v
                ev[n_edges] = w
                n_edges += 1
                low[v] = min(low[v], disc[w])
            continue
        depth -= 1
        if depth == 0:
            break
        u = stack[depth - 1]
        low[u] = min(low[u], low[v])
        if low[v] >= disc[u]:
            if u != head:
                cut[u] = True
            block_start[n_blocks] = n_bv
            while True:
                n_edges -= 1
                a, b = eu[n_edges], ev[n_edges]
                if stamp[a] != n_blocks:
                    stamp[a] = n_blocks
                    block_vertex[n_bv] = a
                    n_bv += 1
                if stamp[b] != n_blocks:
                    stamp[b] = n_blocks
                    block_vertex[n_bv] = b
                    n_bv += 1
                if a == u and b == v:
                    break
            n_blocks += 1
            block_start[n_blocks] = n_bv

    # vertex -> blocks, as CSR
    count = np.zeros(size + 1, np.int64)
    for p in range(n_bv):
        count[block_vertex[p] + 1] += 1
    for v in range(size):
        count[v + 1] += count[v]
    fill_at = count[:size].copy()
    of_vertex = np.empty(n_bv, np.int64)
    for b in range(n_blocks):
        for p in range(block_start[b], block_start[b + 1]):
            v = block_vertex[p]
            of_vertex[fill_at[v]] = b
            fill_at[v] += 1

    best = np.zeros(n_blocks, np.int64)
    done = np.zeros(n_blocks, np.bool_)
    queue = np.empty(n_blocks, np.int64)
    qh, qt = 0, 0
    for p in range(count[head], count[head + 1]):
        b = of_vertex[p]
        best[b] = _block_weight(block_vertex, block_start, b, head, head, even)
        done[b] = True
        queue[qt] = b
        qt += 1
    tree = 0
    while qh < qt:
        b = queue[qh]
        qh += 1
        tree = max(tree, best[b])
        for p in range(block_start[b], block_start[b + 1]):
            v = block_vertex[p]
            if not cut[v]:
                continue
            for q in range(count[v], count[v + 1]):
                j = of_vertex[q]
                if not done[j]:
                    done[j] = True
                    best[j] = best[b] + _block_weight(block_vertex, block_start, j, v, head, even)
                    queue[qt] = j
                    qt += 1
    return min(_colour_ub(m, count_even), tree)


@njit
def _block_weight(block_vertex, block_start, b, entry, head, even):
    cells, ev = 0, 0
    for p in range(block_start[b], block_start[b + 1]):
        v = block_vertex[p]
        if v != entry and v != head:
            cells += 1
            if even[v]:
                ev += 1
    return _colour_ub(cells, ev)


@njit
def _ahead(board, r, c):
    n = board.shape[0]
    best = 0
    for k in range(4):
        nr = (r + DR[k]) % n
        nc = (c + DC[k]) % n
        if board[nr, nc]:
            continue
        board[nr, nc] = 1
        best = max(best, 1 + nb_usable(board, nr, nc))
        board[nr, nc] = 0
    return best


@njit
def nb_fill_move(board, heads, heading, me):
    n = board.shape[0]
    best, best_value, best_onward = 0, -1, 5
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r = (heads[me, 0] + DR[h]) % n
        c = (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        value = _ahead(board, r, c)
        onward = 0
        for k in range(4):
            if board[(r + DR[k]) % n, (c + DC[k]) % n] == 0:
                onward += 1
        board[r, c] = 0
        if value > best_value or (value == best_value and onward < best_onward):
            best, best_value, best_onward = move, value, onward
    return best
