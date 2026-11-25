"""Filling a region nobody else can reach: when a rider is sealed off, how to spend its cells.

A rider is *isolated* when no living opponent's head touches its region (the free cells it can still
reach): from then on nothing anyone else does changes how long it lives, and the game for it is the
longest path through its own region.

`usable` bounds that path from above, as the smaller of two bounds:

* the colour bound: moves alternate the colour of a chessboard colouring, so a path holds at most
  2 * min(a, b) + 1 cells of a region with a cells of one colour and b of the other;
* the room-tree bound: a path that leaves a room through a cut cell (a cell whose removal splits the
  region) never comes back, so it uses one chain of rooms from the head's to a leaf of the tree of
  rooms. Rooms are the biconnected components of the region graph with the head as one more vertex;
  each counts at most its own colour bound.

`fill_move` looks two of our moves ahead and takes the move whose best continuation keeps the most
usable cells; ties go to the move with the fewest free neighbours (hugging the wall), then to forward,
left, right. Measured in experiments/2026-11-04-rooms-and-solver against greedy space-filling.
"""

from collections import deque

import numpy as np

from submission.tron.encoding import DC, DR, TURN


def region(board, r, c):
    """Mask of the free cells reachable from a head at (r, c), the head excluded."""
    n = board.shape[0]
    seen = np.zeros(board.shape, np.bool_)
    seen[r, c] = True
    queue = deque([(r, c)])
    while queue:
        cr, cc = queue.popleft()
        for k in range(4):
            nr, nc = (cr + DR[k]) % n, (cc + DC[k]) % n
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = True
                queue.append((nr, nc))
    seen[r, c] = False
    return seen


def isolated(board, heads, alive, me):
    """True when no living opponent's head is next to a cell of our region."""
    n = board.shape[0]
    mask = region(board, heads[me, 0], heads[me, 1])
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        for k in range(4):
            if mask[(heads[i, 0] + DR[k]) % n, (heads[i, 1] + DC[k]) % n]:
                return False
    return True


def _colour_ub(count, even):
    return min(count, 2 * min(even, count - even) + 1)


def usable(board, r, c):
    """Upper bound on the cells a head at (r, c) can still enter: min(colour bound, room-tree bound)."""
    n = board.shape[0]
    mask = region(board, r, c)
    rows, cols = np.nonzero(mask)
    m = len(rows)
    if m == 0:
        return 0
    head = m                                          # the head is vertex m, the cells 0 .. m-1
    index = np.full(board.shape, -1, np.int64)
    index[rows, cols] = np.arange(m)
    index[r, c] = head
    row = [int(x) for x in rows] + [int(r)]
    col = [int(x) for x in cols] + [int(c)]
    even = [(row[v] + col[v]) % 2 == 0 for v in range(m + 1)]

    def neighbours(v):
        out = []
        for k in range(4):
            w = index[(row[v] + DR[k]) % n, (col[v] + DC[k]) % n]
            if w >= 0:
                out.append(int(w))
        return out

    blocks, cut = _biconnected(head, neighbours, m + 1)
    colour = _colour_ub(m, sum(even[:m]))
    return min(colour, _room_tree(blocks, cut, head, even))


def _biconnected(root, neighbours, size):
    """Biconnected components (Tarjan, iterative) of the graph reachable from `root`.

    Returns (blocks as vertex lists, cut[v] for every vertex). The root is never marked cut: the
    room tree starts there anyway."""
    disc = [-1] * size
    low = [0] * size
    cut = [False] * size
    blocks, edges = [], []
    disc[root] = low[root] = 0
    t = 1
    stack = [(root, -1, neighbours(root), 0)]
    while stack:
        v, parent, adj, k = stack[-1]
        if k < len(adj):
            stack[-1] = (v, parent, adj, k + 1)
            w = adj[k]
            if w == parent:
                continue
            if disc[w] < 0:
                disc[w] = low[w] = t
                t += 1
                edges.append((v, w))
                stack.append((w, v, neighbours(w), 0))
            elif disc[w] < disc[v]:
                edges.append((v, w))
                low[v] = min(low[v], disc[w])
            continue
        stack.pop()
        if not stack:
            break
        u = stack[-1][0]
        low[u] = min(low[u], low[v])
        if low[v] >= disc[u]:
            if u != root:
                cut[u] = True
            block, seen = [], set()
            while True:
                a, b = edges.pop()
                for x in (a, b):
                    if x not in seen:
                        seen.add(x)
                        block.append(x)
                if (a, b) == (u, v):
                    break
            blocks.append(block)
    return blocks, cut


def _room_tree(blocks, cut, head, even):
    """The best chain of rooms from the head's rooms down the tree, each at most its colour bound."""
    of_vertex = {}
    for b, block in enumerate(blocks):
        for v in block:
            of_vertex.setdefault(v, []).append(b)

    def weight(b, entry):
        cells = [v for v in blocks[b] if v != entry and v != head]
        return _colour_ub(len(cells), sum(even[v] for v in cells))

    best = [0] * len(blocks)
    done = [False] * len(blocks)
    queue = deque()
    for b in of_vertex.get(head, []):
        best[b] = weight(b, head)
        done[b] = True
        queue.append(b)
    result = 0
    while queue:
        b = queue.popleft()
        result = max(result, best[b])
        for v in blocks[b]:
            if not cut[v]:
                continue
            for j in of_vertex[v]:
                if not done[j]:
                    done[j] = True
                    best[j] = best[b] + weight(j, v)
                    queue.append(j)
    return result


def _ahead(board, r, c):
    """Most cells provably reachable after taking (r, c): one more move plus the usable cells after it."""
    n = board.shape[0]
    best = 0
    for k in range(4):
        nr, nc = (r + DR[k]) % n, (c + DC[k]) % n
        if board[nr, nc]:
            continue
        board[nr, nc] = 1
        best = max(best, 1 + usable(board, nr, nc))
        board[nr, nc] = 0
    return best


def fill_move(board, heads, heading, me):
    """The move that keeps the most usable cells two moves ahead (0 forward when every move crashes)."""
    n = board.shape[0]
    best, best_value, best_onward = 0, -1, 5
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        value = _ahead(board, r, c)
        onward = sum(board[(r + DR[k]) % n, (c + DC[k]) % n] == 0 for k in range(4))
        board[r, c] = 0
        if value > best_value or (value == best_value and onward < best_onward):
            best, best_value, best_onward = move, value, onward
    return best
