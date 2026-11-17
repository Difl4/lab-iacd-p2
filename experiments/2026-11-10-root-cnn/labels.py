"""Exact labels for the root CNN, per rider, about its own space.

- Doors: the rider's territory (cells it reaches strictly first) touches free cells that are not its own; those
  touching cells of its territory are door cells, grouped into openings (8-connected), each labelled with its width
  (cells in the opening). Every opening, not only the smallest.
- Plugs: a free cell whose filling cuts the rider off from part of the space it can reach now, labelled with the
  cells cut off (0 for every other cell). Articulation points of the free cells, found by one depth-first search from
  the rider's head (Tarjan's low-link), so the cut is measured from the rider's side.
- Chokes and the race to them: a choke cell is a plug that cuts the rider off from at least half the cells it can
  reach (and from at least `least`): filled, it leaves the rider the smaller part. The race is who can step onto it
  first, the rider or the nearest other one. Measured on 60 archive games: a rider with a choke cell another rider
  reaches first or tied is left on the smaller side within 30 turns in 35% of positions, against 6% of all.

- Cuts that happened (not a property of the position: read from the game's later turns). Between turn s and a
  later turn u the rider keeps the free cells it can still reach at u; the cells it could reach at s that are still
  free at u but out of its reach are lost. The line is what was filled in between to take them: of the ways the
  rider could have walked at s between its side at u (its head, the cells it keeps) and a lost piece, those that
  cross the fewest cells filled since, and the filled cells on them (the cell its head was on at s is crossed like
  one of them, being its own trail, but is no part of the line: it was not free at s). One cell thick where a single cell closed the
  way (it has the rider's side and a lost cell at its sides), the whole crossing where the barrier is thicker (a
  corridor the rider filled behind itself). No room, door or shape is assumed: the line is whatever the riders
  drew, curved, by several of them, with the area it took. `cuts.py` measures how these closings look in the
  archive.

    doors(owner, board, i) -> int16 (n, n): the width of the opening each door cell belongs to, 0 elsewhere
    plugs(board, head) -> int32 (n, n): the cells cut off from the head by filling each cell, 0 elsewhere
    reach(board, head) -> bool (n, n): the free cells joined to the head by sides
    moves(board, heads) -> int32 (n, n): moves the nearest of the heads needs to step onto each free cell, -1 if none can
    race(board, head, others) -> the choke cells (bool), the rider's moves to each cell, the nearest other's
    cut(laid, s, u, head_s, head_u, own) -> two bool (n, n): lost cells (among `own`), the line
"""

import numpy as np
from numba import njit

DR = np.array([-1, 0, 1, 0], np.int64)
DC = np.array([0, 1, 0, -1], np.int64)


@njit(cache=True)
def doors(owner, board, i):
    n = owner.shape[0]
    door = np.zeros((n, n), np.bool_)
    for r in range(n):
        for c in range(n):
            if owner[r, c] != i:
                continue
            for d in range(4):
                rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
                if board[rr, cc] == 0 and owner[rr, cc] != i:
                    door[r, c] = True
                    break
    width = np.zeros((n, n), np.int16)
    seen = np.zeros((n, n), np.bool_)
    qr = np.empty(n * n, np.int64)
    qc = np.empty(n * n, np.int64)
    for r0 in range(n):
        for c0 in range(n):
            if not door[r0, c0] or seen[r0, c0]:
                continue
            seen[r0, c0] = True
            qr[0], qc[0] = r0, c0
            head, tail = 0, 1
            while head < tail:                            # one opening: door cells joined by sides or corners
                r, c = qr[head], qc[head]
                head += 1
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        rr, cc = (r + dr) % n, (c + dc) % n
                        if door[rr, cc] and not seen[rr, cc]:
                            seen[rr, cc] = True
                            qr[tail], qc[tail] = rr, cc
                            tail += 1
            for k in range(tail):
                width[qr[k], qc[k]] = min(tail, 32767)
    return width


@njit(cache=True)
def plugs(board, head):
    """Iterative Tarjan from the head (the head cell is the root; it is occupied, so only the rider's search passes
    it). cut[v] = cells of the child subtrees that only reach the head through v."""
    n = board.shape[0]
    N = n * n
    disc = np.full(N, -1, np.int64)
    low = np.zeros(N, np.int64)
    size = np.ones(N, np.int64)
    parent = np.full(N, -1, np.int64)
    nxt = np.zeros(N, np.int64)                           # next direction to try per node
    cut = np.zeros(N, np.int64)
    stack = np.empty(N, np.int64)
    root = head[0] * n + head[1]
    disc[root] = low[root] = 0
    t, top = 1, 0
    stack[0] = root
    while top >= 0:
        v = stack[top]
        if nxt[v] < 4:
            d = nxt[v]
            nxt[v] += 1
            r, c = v // n, v % n
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            w = rr * n + cc
            if board[rr, cc] != 0 and w != root:          # the head is occupied, yet a route straight back to it
                continue                                  # is a real alternative
            if disc[w] < 0:
                disc[w] = low[w] = t
                t += 1
                parent[w] = v
                top += 1
                stack[top] = w
            elif w != parent[v]:
                low[v] = min(low[v], disc[w])
        else:
            top -= 1
            p = parent[v]
            if p >= 0:
                low[p] = min(low[p], low[v])
                size[p] += size[v]
                if p != root and low[v] >= disc[p]:
                    cut[p] += size[v]                     # v's subtree reaches the head only through p
    out = np.zeros((n, n), np.int32)
    for v in range(N):
        if cut[v] > 0:
            out[v // n, v % n] = cut[v]
    return out


@njit(cache=True)
def reach(board, head):
    n = board.shape[0]
    seen = np.zeros((n, n), np.bool_)
    q = np.empty(n * n, np.int64)
    q[0] = head[0] * n + head[1]
    first, tail = 0, 1
    while first < tail:
        r, c = q[first] // n, q[first] % n
        first += 1
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and not seen[rr, cc]:
                seen[rr, cc] = True
                q[tail] = rr * n + cc
                tail += 1
    return seen


@njit(cache=True)
def moves(board, heads):
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    q = np.empty(n * n, np.int64)
    tail = 0
    for j in range(len(heads)):
        for d in range(4):
            rr, cc = (heads[j, 0] + DR[d]) % n, (heads[j, 1] + DC[d]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = 1
                q[tail] = rr * n + cc
                tail += 1
    first = 0
    while first < tail:
        r, c = q[first] // n, q[first] % n
        first += 1
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q[tail] = rr * n + cc
                tail += 1
    return dist


def race(board, head, others, least=20):
    head = np.asarray(head, np.int64)
    choke = plugs(board, head) >= max(least, reach(board, head).sum() / 2)
    return choke, moves(board, head[None]), moves(board, np.asarray(others, np.int64).reshape(-1, 2))


@njit(cache=True)
def cut(laid, s, u, head_s, head_u, own):
    """`laid`: the turn each cell was filled (-1 never), so the board at turn t is 0 <= laid <= t. The rider's head
    is at head_s at turn s and at head_u at turn u >= s, alive at both. Lost cells are counted only where `own` is
    set (the rider's territory at s, or everything); the line is the one around the pieces those cells are in."""
    n = laid.shape[0]
    now = np.zeros((n, n), np.uint8)
    then = np.zeros((n, n), np.uint8)
    for r in range(n):
        for c in range(n):
            if laid[r, c] >= 0:
                now[r, c] = laid[r, c] <= s
                then[r, c] = laid[r, c] <= u
    could = reach(now, head_s)
    kept = reach(then, head_u)
    lost = np.zeros((n, n), np.bool_)
    line = np.zeros((n, n), np.bool_)
    far = n * n + 1
    # cells filled since s that must be crossed to get there from the rider's side at u, walking where it could at s
    cost = np.full((n, n), far, np.int32)
    q = np.empty(n * n, np.int64)
    nxt = np.empty(n * n, np.int64)
    cost[head_u[0], head_u[1]] = 0
    q[0] = head_u[0] * n + head_u[1]
    tail = 1
    any_lost = False
    for r in range(n):
        for c in range(n):
            if kept[r, c]:
                cost[r, c] = 0
                q[tail] = r * n + c
                tail += 1
            elif could[r, c] and then[r, c] == 0 and own[r, c]:
                lost[r, c] = True
                any_lost = True
    if not any_lost:
        return lost, line
    # its pieces at s may be joined only through the cell its head was on: walked like a cell of its trail since
    could[head_s[0], head_s[1]] = True
    step = then & (1 - now)
    step[head_s[0], head_s[1]] = 1
    level = 0
    while tail:
        first, ntail = 0, 0
        while first < tail:
            r, c = q[first] // n, q[first] % n
            first += 1
            for d in range(4):
                rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
                if not could[rr, cc] or cost[rr, cc] != far:
                    continue
                if step[rr, cc]:                             # filled since s: one more cell crossed
                    cost[rr, cc] = level + 1
                    nxt[ntail] = rr * n + cc
                    ntail += 1
                else:
                    cost[rr, cc] = level
                    q[tail] = rr * n + cc
                    tail += 1
        q, nxt = nxt, q
        tail = ntail
        level += 1
    # back from the lost cells along the cheapest ways: the cells filled since s met on them are the line
    seen = kept.copy()
    seen[head_u[0], head_u[1]] = True
    tail = 0
    for r in range(n):
        for c in range(n):
            if lost[r, c]:
                seen[r, c] = True
                q[tail] = r * n + c
                tail += 1
    first = 0
    while first < tail:
        r, c = q[first] // n, q[first] % n
        first += 1
        line[r, c] = then[r, c] == 1 and now[r, c] == 0
        before = cost[r, c] - step[r, c]
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if could[rr, cc] and not seen[rr, cc] and cost[rr, cc] == before:
                seen[rr, cc] = True
                q[tail] = rr * n + cc
                tail += 1
    return lost, line
