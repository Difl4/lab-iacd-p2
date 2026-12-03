"""Territory counted as a tree of chambers, aware of the battlefront: what a rider can really use of the cells it
reaches first.

After a1k0n's "applied graph theory" (post-mortem of the 2010 Google AI Challenge, and `max_articulated_space` in his
bot; the chamber tree is iouri's idea, from the contest's forum). A cell belongs to a rider's territory when it reaches
it strictly first. Chambers are the biconnected components of that territory with the head as one more cell: going
from one to the next goes through a cut cell and there is no coming back. A chamber is on the battlefront when one of
its cells (not the one we enter by) touches a free cell that is not ours, or another living head.

The value of a chamber is the best of
* staying: its own cells, at most its colour bound (`fill._colour_ub`);
* going on to a child whose own value is away from the battlefront: our cells plus the child's value (we fill this
  chamber first, nobody can stop us);
* going on to a child whose value is on the battlefront: the steps to its entrance plus the child's value (we cannot
  fill this one first, the opponent would close the other).

Staying is ours: a1k0n keeps it only for a chamber without children, so a chamber of 1,000 cells with a nub of 3 on
the battlefront would be worth about the nub.
"""

from collections import deque

import numpy as np

from tron.encoding import DC, DR
from tron.standard.fill import _biconnected, _colour_ub


def _voronoi(board, heads, alive):
    """(dist, owner): steps from the nearest living head (-1 unreached), its rider (-2 a tie); as in `territory`."""
    n = board.shape[0]
    dist = np.full(board.shape, -1, np.int32)
    owner = np.full(board.shape, -1, np.int32)
    queue = deque()
    for i in range(len(alive)):
        if alive[i]:
            r, c = heads[i]
            owner[r, c] = i if dist[r, c] == -1 else -2
            dist[r, c] = 0
            queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for k in range(4):
            nr, nc = (r + DR[k]) % n, (c + DC[k]) % n
            if board[nr, nc]:
                continue
            if dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                owner[nr, nc] = owner[r, c]
                queue.append((nr, nc))
            elif dist[nr, nc] == dist[r, c] + 1 and owner[nr, nc] != owner[r, c]:
                owner[nr, nc] = -2
    return dist, owner


def chamber_values(board, heads, alive):
    """The value of each rider's chamber tree, from its head (0 for the dead)."""
    dist, owner = _voronoi(board, heads, alive)
    values = np.zeros(len(alive), np.int32)
    for i in range(len(alive)):
        if alive[i]:
            values[i] = _rider_value(board, dist, owner, i, int(heads[i][0]), int(heads[i][1]))
    return values


def _rider_value(board, dist, owner, me, hr, hc):
    n = board.shape[0]
    if owner[hr, hc] != me:                          # two heads on one cell
        return 0

    def around(v):
        return [((v // n + DR[k]) % n, (v % n + DC[k]) % n) for k in range(4)]

    def neighbours(v):
        return [r * n + c for r, c in around(v) if owner[r, c] == me]

    def on_front(v):
        return any(owner[r, c] != me and (board[r, c] == 0 or dist[r, c] == 0) for r, c in around(v))

    root = hr * n + hc
    blocks, _ = _biconnected(root, neighbours, n * n)
    steps = {v: int(dist[v // n, v % n]) for block in blocks for v in block}
    below = {}                                       # entry vertex -> its blocks; the entry is the nearest to the head
    for block in blocks:
        below.setdefault(min(block, key=lambda v: steps[v]), []).append(block)

    def value(entry):
        """(value, on the battlefront) of the best chamber entered through `entry`."""
        best = (0, False)
        for block in below.get(entry, []):
            cells = [v for v in block if v != entry]
            own = _colour_ub(len(cells), sum((v // n + v % n) % 2 == 0 for v in cells))
            best = max(best, (own, any(on_front(v) for v in cells)))
            for v in cells:
                if v in below:
                    child, front = value(v)
                    best = max(best, ((steps[v] - steps[entry] if front else own) + child, front))
        return best                                  # on equal values, the one on the battlefront

    return value(root)[0]
