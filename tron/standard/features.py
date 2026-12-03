"""Board analysis for one game: reachable space, territory, egocentric windows, move features."""

from collections import deque

import numpy as np

from tron.encoding import DC, DR, TURN


def _neighbours(r, c, n):
    return ((r - 1) % n, c), (r, (c + 1) % n), ((r + 1) % n, c), (r, (c - 1) % n)


def space(board, r, c):
    """Free cells a head at (r, c) can still reach; (r, c) itself is not counted, free or not."""
    n = board.shape[0]
    seen = np.zeros(board.shape, dtype=np.bool_)
    seen[r, c] = True
    queue = deque([(r, c)])
    count = 0
    while queue:
        cr, cc = queue.popleft()
        for nr, nc in _neighbours(cr, cc, n):
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = True
                count += 1
                queue.append((nr, nc))
    return count


def territory(board, heads, alive):
    """Free cells each living rider reaches strictly before every other rider.

    One breadth-first search from all living heads at once. A cell reached first by two riders at
    the same distance belongs to nobody, and so does every cell reached first through it.
    """
    n = board.shape[0]
    dist = np.full(board.shape, -1, dtype=np.int32)
    owner = np.full(board.shape, -1, dtype=np.int32)    # rider index, or -2 for a tie
    queue = deque()
    for i in range(len(alive)):
        if alive[i]:
            r, c = heads[i]
            dist[r, c] = 0
            owner[r, c] = i if owner[r, c] == -1 else -2
            queue.append((r, c))
    counts = np.zeros(len(alive), dtype=np.int32)
    while queue:
        r, c = queue.popleft()
        for nr, nc in _neighbours(r, c, n):
            if board[nr, nc]:
                continue
            if dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                owner[nr, nc] = owner[r, c]
                queue.append((nr, nc))
            elif dist[nr, nc] == dist[r, c] + 1 and owner[nr, nc] != owner[r, c]:
                owner[nr, nc] = -2
    for r in range(n):
        for c in range(n):
            if dist[r, c] > 0 and owner[r, c] >= 0:
                counts[owner[r, c]] += 1
    return counts


def territory_front(board, heads, alive, me):
    """(`territory`, the length of our front: pairs of adjacent cells, ours and a reached free one that is not)."""
    n = board.shape[0]
    dist = np.full(board.shape, -1, dtype=np.int32)
    owner = np.full(board.shape, -1, dtype=np.int32)
    queue = deque()
    for i in range(len(alive)):
        if alive[i]:
            r, c = heads[i]
            owner[r, c] = i if dist[r, c] == -1 else -2
            dist[r, c] = 0
            queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for nr, nc in _neighbours(r, c, n):
            if board[nr, nc]:
                continue
            if dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                owner[nr, nc] = owner[r, c]
                queue.append((nr, nc))
            elif dist[nr, nc] == dist[r, c] + 1 and owner[nr, nc] != owner[r, c]:
                owner[nr, nc] = -2
    counts = np.zeros(len(alive), dtype=np.int32)
    front = 0
    for r in range(n):
        for c in range(n):
            if dist[r, c] > 0 and owner[r, c] >= 0:
                counts[owner[r, c]] += 1
                if owner[r, c] == me:
                    front += sum(dist[a, b] > 0 and owner[a, b] != me for a, b in _neighbours(r, c, n))
    return counts, int(front)


def window(board, r, c, heading, k):
    """The k x k cells around (r, c), rotated so `heading` points up (row 0 is straight ahead).

    Cell [i, j] lies (k//2 - i) steps forward and (j - k//2) steps to the right of the head.
    """
    n = board.shape[0]
    half = k // 2
    right = (heading + 1) % 4
    out = np.empty((k, k), dtype=np.uint8)
    for i in range(k):
        f = half - i
        for j in range(k):
            s = j - half
            out[i, j] = board[(r + f * DR[heading] + s * DR[right]) % n,
                              (c + f * DC[heading] + s * DC[right]) % n]
    return out


TRAILS, OPPONENT_HEADS, OPPONENT_NEXT = 0, 1, 2
CHANNELS = 3


def _to_window(n, k, r0, c0, h0, r, c):
    """Window coordinates (i, j) of board cell (r, c) for a head at (r0, c0) facing h0, or None."""
    dr, dc = (r - r0) % n, (c - c0) % n
    dr = dr - n if dr > n // 2 else dr
    dc = dc - n if dc > n // 2 else dc
    right = (h0 + 1) % 4
    i = k // 2 - (dr * DR[h0] + dc * DC[h0])
    j = k // 2 + (dr * DR[right] + dc * DC[right])
    return (i, j) if 0 <= i < k and 0 <= j < k else None


def rider_window(board, heads, heading, alive, i, k):
    """Rider i's (CHANNELS, k, k) window: trails, opponent heads, cells opponents can enter next,
    rotated so its heading points up (as `window`)."""
    n = board.shape[0]
    r0, c0, h0 = int(heads[i, 0]), int(heads[i, 1]), int(heading[i])
    out = np.zeros((CHANNELS, k, k), np.uint8)
    out[TRAILS] = window(board, r0, c0, h0, k)
    for j in range(len(alive)):
        if j == i or not alive[j]:
            continue
        cell = _to_window(n, k, r0, c0, h0, int(heads[j, 0]), int(heads[j, 1]))
        if cell:
            out[OPPONENT_HEADS][cell] = 1
        for move in range(3):
            h = (int(heading[j]) + TURN[move]) % 4
            r, c = (int(heads[j, 0]) + DR[h]) % n, (int(heads[j, 1]) + DC[h]) % n
            if board[r, c] == 0:
                cell = _to_window(n, k, r0, c0, h0, r, c)
                if cell:
                    out[OPPONENT_NEXT][cell] = 1
    return out


def next_cells(board, heads, heading, alive, me):
    """Mask of the free cells some living opponent of `me` can enter on the next turn."""
    n = board.shape[0]
    mask = np.zeros(board.shape, dtype=np.uint8)
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        for move in range(3):
            h = (heading[i] + TURN[move]) % 4
            r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
            if board[r, c] == 0:
                mask[r, c] = 1
    return mask


#: columns of `move_features`
CRASH, CONTESTED, SPACE, TERRITORY = 0, 1, 2, 3


def move_features(board, heads, heading, alive, me):
    """For each of rider `me`'s moves (forward, left, right): what the board looks like after it.

    Columns: crash (the target is a trail), contested (an opponent can also enter it next turn),
    space (free cells reachable from it) and territory (cells reached first from it, opponents
    unmoved). A crashing move has zeros after its crash flag.
    """
    n = board.shape[0]
    out = np.zeros((3, 4), dtype=np.float32)
    contested = next_cells(board, heads, heading, alive, me)
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            out[move, CRASH] = 1
            continue
        out[move, CONTESTED] = contested[r, c]
        after = board.copy()
        after[r, c] = 1
        moved = heads.copy()
        moved[me] = (r, c)
        out[move, SPACE] = space(after, r, c)
        out[move, TERRITORY] = territory(after, moved, alive)[me]
    return out
