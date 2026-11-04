"""The room-tree bound: a path leaves a block through a choke cell and never comes back, so it uses one
chain of blocks from the head's block to a leaf. Bound = best chain, each block at most its own colour
bound. Never below the colour bound's tightness, never below the optimum."""

from collections import defaultdict

import numpy as np

from harvest import region_of, rooms


def colour_ub(cells):
    a = sum((r + c) % 2 == 0 for r, c in cells)
    return min(len(cells), 2 * min(a, len(cells) - a) + 1)


def tree_bound(cells, head):
    if not cells:
        return 0
    cut, comps = rooms(cells, head)
    comps = [set(c) for c in comps]
    by_vertex = defaultdict(list)
    for i, comp in enumerate(comps):
        for v in comp:
            by_vertex[v].append(i)

    def walk(i, entry, seen):
        here = colour_ub([cells[v] for v in comps[i] if v != entry and v != -1])
        down = 0
        for v in comps[i]:
            if v != entry and v in cut:
                for j in by_vertex[v]:
                    if j not in seen:
                        seen.add(j)
                        down = max(down, walk(j, v, seen))
                        seen.discard(j)
        return here + down
    return max((walk(i, -1, {i}) for i in by_vertex[-1]), default=0)


def usable_after(board, r, c):
    """Upper bound on the cells still usable from a head at (r, c): min(colour bound, room-tree bound)."""
    mask = region_of(board, r, c)
    cells = [tuple(map(int, rc)) for rc in zip(*np.nonzero(mask))]
    return min(colour_ub(cells), tree_bound(cells, (r, c))) if cells else 0
