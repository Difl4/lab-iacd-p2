"""Battlefront-aware room-tree values for minimax leaves."""

import numpy as np

from tron.optimized._jit import njit
from tron.optimized.features import nb_neighbour


@njit
def nb_battlefront_tree(board, heads, alive):
    """Per-rider room-tree value, stopping at the nearest territorial battlefront on each branch."""
    n = board.shape[0]
    riders = alive.shape[0]
    owner = np.full((n, n), -1, np.int16)
    distance = np.full((n, n), -1, np.int16)
    qr = np.empty(n * n + riders, np.int16)
    qc = np.empty(n * n + riders, np.int16)

    tail = 0
    for i in range(riders):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            if distance[r, c] < 0:
                owner[r, c] = i
                distance[r, c] = 0
            else:
                owner[r, c] = -2
            qr[tail], qc[tail] = r, c
            tail += 1

    head = 0
    while head < tail:
        r, c = qr[head], qc[head]
        head += 1
        next_distance = distance[r, c] + 1
        for k in range(4):
            nr, nc = nb_neighbour(r, c, k, n)
            if board[nr, nc] != 0:
                continue
            if distance[nr, nc] < 0:
                distance[nr, nc] = next_distance
                owner[nr, nc] = owner[r, c]
                qr[tail], qc[tail] = nr, nc
                tail += 1
            elif distance[nr, nc] == next_distance and owner[nr, nc] != owner[r, c]:
                owner[nr, nc] = -2

    front = np.zeros((n, n), np.bool_)
    for r in range(n):
        for c in range(n):
            i = owner[r, c]
            if board[r, c] != 0 or i < 0:
                continue
            for k in range(4):
                nr, nc = nb_neighbour(r, c, k, n)
                if owner[nr, nc] >= 0 and owner[nr, nc] != i:
                    front[r, c] = True
                    break
                if board[nr, nc] == 0 and owner[nr, nc] == -2:
                    front[r, c] = True
                    break

    values = np.zeros(riders, np.int32)
    for i in range(riders):
        if alive[i]:
            values[i] = _player_tree_value(board, owner, front, heads[i, 0], heads[i, 1], i)
    return values


@njit
def _player_tree_value(board, owner, front, hr, hc, player):
    n = board.shape[0]
    index = np.full((n, n), -1, np.int32)
    row = np.empty(n * n + 1, np.int32)
    col = np.empty(n * n + 1, np.int32)
    cells = 0
    for r in range(n):
        for c in range(n):
            if board[r, c] == 0 and owner[r, c] == player:
                index[r, c] = cells
                row[cells], col[cells] = r, c
                cells += 1
    if cells == 0:
        return 0

    root = cells
    row[root], col[root] = hr, hc
    size = cells + 1
    adj = np.full((size, 4), -1, np.int32)
    degree = np.zeros(size, np.int32)
    for v in range(size):
        for k in range(4):
            nr, nc = nb_neighbour(row[v], col[v], k, n)
            w = index[nr, nc]
            if w >= 0:
                adj[v, degree[v]] = w
                degree[v] += 1

    disc = np.full(size, -1, np.int32)
    low = np.zeros(size, np.int32)
    cut = np.zeros(size, np.bool_)
    parent = np.full(size, -1, np.int32)
    nxt = np.zeros(size, np.int32)
    dfs = np.empty(size, np.int32)
    edge_u = np.empty(4 * size, np.int32)
    edge_v = np.empty(4 * size, np.int32)
    block_vertex = np.empty(4 * size, np.int32)
    block_start = np.zeros(size + 1, np.int32)
    stamp = np.full(size, -1, np.int32)

    disc[root] = 0
    low[root] = 0
    time = 1
    depth = 1
    dfs[0] = root
    edge_count = 0
    blocks = 0
    block_vertices = 0
    while depth > 0:
        v = dfs[depth - 1]
        if nxt[v] < degree[v]:
            w = adj[v, nxt[v]]
            nxt[v] += 1
            if w == parent[v]:
                continue
            if disc[w] < 0:
                disc[w] = time
                low[w] = time
                time += 1
                parent[w] = v
                edge_u[edge_count], edge_v[edge_count] = v, w
                edge_count += 1
                dfs[depth] = w
                depth += 1
            elif disc[w] < disc[v]:
                edge_u[edge_count], edge_v[edge_count] = v, w
                edge_count += 1
                low[v] = min(low[v], disc[w])
            continue

        depth -= 1
        if depth == 0:
            break
        u = dfs[depth - 1]
        low[u] = min(low[u], low[v])
        if low[v] >= disc[u]:
            if u != root:
                cut[u] = True
            block_start[blocks] = block_vertices
            while True:
                edge_count -= 1
                a, b = edge_u[edge_count], edge_v[edge_count]
                if stamp[a] != blocks:
                    stamp[a] = blocks
                    block_vertex[block_vertices] = a
                    block_vertices += 1
                if stamp[b] != blocks:
                    stamp[b] = blocks
                    block_vertex[block_vertices] = b
                    block_vertices += 1
                if a == u and b == v:
                    break
            blocks += 1
            block_start[blocks] = block_vertices

    if blocks == 0:
        return 0

    vertex_count = np.zeros(size + 1, np.int32)
    for p in range(block_vertices):
        vertex_count[block_vertex[p] + 1] += 1
    for v in range(size):
        vertex_count[v + 1] += vertex_count[v]
    fill_at = vertex_count[:size].copy()
    vertex_blocks = np.empty(block_vertices, np.int32)
    for b in range(blocks):
        for p in range(block_start[b], block_start[b + 1]):
            v = block_vertex[p]
            vertex_blocks[fill_at[v]] = b
            fill_at[v] += 1

    best_to_entry = np.zeros(blocks, np.int32)
    entry_vertex = np.full(blocks, root, np.int32)
    done = np.zeros(blocks, np.bool_)
    queue = np.empty(blocks, np.int32)
    seen = np.full(size, -1, np.int32)
    path_distance = np.empty(size, np.int32)
    path_queue = np.empty(size, np.int32)
    member = np.zeros(size, np.bool_)
    qh, qt = 0, 0
    result = 0

    for p in range(vertex_count[root], vertex_count[root + 1]):
        b = vertex_blocks[p]
        done[b] = True
        queue[qt] = b
        qt += 1

    while qh < qt:
        b = queue[qh]
        qh += 1
        entry = entry_vertex[b]
        for p in range(block_start[b], block_start[b + 1]):
            member[block_vertex[p]] = True

        path_qh, path_qt = 0, 1
        path_queue[0] = entry
        seen[entry] = b
        path_distance[entry] = 0
        nearest_front = -1
        while path_qh < path_qt:
            v = path_queue[path_qh]
            path_qh += 1
            if v != root and front[row[v], col[v]]:
                nearest_front = path_distance[v]
                break
            for k in range(degree[v]):
                w = adj[v, k]
                if member[w] and seen[w] != b:
                    seen[w] = b
                    path_distance[w] = path_distance[v] + 1
                    path_queue[path_qt] = w
                    path_qt += 1

        if nearest_front >= 0:
            result = max(result, best_to_entry[b] + nearest_front)
        else:
            room_cells, room_even = 0, 0
            for p in range(block_start[b], block_start[b + 1]):
                v = block_vertex[p]
                if v == entry or v == root:
                    continue
                room_cells += 1
                if (row[v] + col[v]) % 2 == 0:
                    room_even += 1
            path_to_children = best_to_entry[b] + min(room_cells, 2 * min(room_even, room_cells - room_even) + 1)
            has_child = False
            for p in range(block_start[b], block_start[b + 1]):
                v = block_vertex[p]
                if not cut[v] or v == entry:
                    continue
                for q in range(vertex_count[v], vertex_count[v + 1]):
                    child = vertex_blocks[q]
                    if not done[child]:
                        done[child] = True
                        best_to_entry[child] = path_to_children
                        entry_vertex[child] = v
                        queue[qt] = child
                        qt += 1
                        has_child = True
            if not has_child:
                result = max(result, path_to_children)

        for p in range(block_start[b], block_start[b + 1]):
            member[block_vertex[p]] = False

    return result
