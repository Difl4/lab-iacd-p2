"""Numba twin of `tron.standard.features`."""

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit

CRASH, CONTESTED, SPACE, TERRITORY = 0, 1, 2, 3


@njit(inline="always")
def _neighbour(r, c, k, n):
    """Cell k (0 north, 1 east, 2 south, 3 west) next to (r, c) on the torus."""
    # Wrapped by comparison, not `%`: `%` by a size known only at run time is an integer division,
    # four per cell in the flood fills (2x slower, experiments/2026-11-04-bitboards).
    if k == 0:
        return (r - 1 if r > 0 else n - 1), c
    if k == 1:
        return r, (c + 1 if c < n - 1 else 0)
    if k == 2:
        return (r + 1 if r < n - 1 else 0), c
    return r, (c - 1 if c > 0 else n - 1)


nb_neighbour = _neighbour                    # the public name, for other packages' flood fills (agents.mcts.value)


@njit
def nb_space(board, r, c):
    n = board.shape[0]
    seen = np.zeros((n, n), np.bool_)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    seen[r, c] = True
    qr[0] = r
    qc[0] = c
    head, tail, count = 0, 1, 0
    while head < tail:
        cr, cc = qr[head], qc[head]
        head += 1
        for k in range(4):
            nr, nc = _neighbour(cr, cc, k, n)
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = True
                count += 1
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
    return count


@njit
def nb_territory(board, heads, alive):
    n = board.shape[0]
    R = alive.shape[0]
    # Small types (dist < 2^15 up to a 181-cell side, owner < 128 riders), owner never cleared (read only where dist
    # was set, which sets it too), walls marked in dist, counts during the fill: about 0.6x the time of the int32
    # version with a separate board read and a counting pass (experiments/2026-11-10-leaf-value, 2,205 positions).
    dist = np.empty((n, n), np.int16)           # -2 a wall, -1 not reached yet: one read per neighbour
    for r in range(n):
        for c in range(n):
            dist[r, c] = -2 if board[r, c] else -1
    owner = np.empty((n, n), np.int8)
    qr = np.empty(n * n + R, np.int16)
    qc = np.empty(n * n + R, np.int16)
    counts = np.zeros(R, np.int32)
    tail = 0
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            if dist[r, c] != 0:                  # a head is a wall on the board
                dist[r, c] = 0
                owner[r, c] = i
            else:                                # two heads on one cell
                owner[r, c] = -2
            qr[tail] = r
            qc[tail] = c
            tail += 1
    head = 0
    while head < tail:
        r, c = np.int64(qr[head]), np.int64(qc[head])
        head += 1
        d = dist[r, c] + 1
        o = owner[r, c]
        for k in range(4):
            nr, nc = _neighbour(r, c, k, n)
            x = dist[nr, nc]
            if x == -1:
                dist[nr, nc] = d
                owner[nr, nc] = o
                if o >= 0:                       # counted as reached; a later tie at the same distance uncounts it
                    counts[o] += 1
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
            elif x == d and owner[nr, nc] != o:
                if owner[nr, nc] >= 0:
                    counts[owner[nr, nc]] -= 1
                owner[nr, nc] = -2
    return counts


@njit
def nb_territory_front(board, heads, alive, me):
    n = board.shape[0]
    R = alive.shape[0]
    # nb_territory, plus the front: a cell taken from the queue has its owner for good, so each pair of adjacent
    # cells is seen once, from the farther one or, at the same distance, from ours.
    front = 0
    dist = np.empty((n, n), np.int16)           # -2 a wall, -1 not reached yet: one read per neighbour
    for r in range(n):
        for c in range(n):
            dist[r, c] = -2 if board[r, c] else -1
    owner = np.empty((n, n), np.int8)
    qr = np.empty(n * n + R, np.int16)
    qc = np.empty(n * n + R, np.int16)
    counts = np.zeros(R, np.int32)
    tail = 0
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            if dist[r, c] != 0:                  # a head is a wall on the board
                dist[r, c] = 0
                owner[r, c] = i
            else:                                # two heads on one cell
                owner[r, c] = -2
            qr[tail] = r
            qc[tail] = c
            tail += 1
    head = 0
    while head < tail:
        r, c = np.int64(qr[head]), np.int64(qc[head])
        head += 1
        d = dist[r, c] + 1
        o = owner[r, c]
        for k in range(4):
            nr, nc = _neighbour(r, c, k, n)
            x = dist[nr, nc]
            if x == -1:
                dist[nr, nc] = d
                owner[nr, nc] = o
                if o >= 0:                       # counted as reached; a later tie at the same distance uncounts it
                    counts[o] += 1
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
            elif x == d and owner[nr, nc] != o:
                if owner[nr, nc] >= 0:
                    counts[owner[nr, nc]] -= 1
                owner[nr, nc] = -2
            elif x > 0 and d > 1:
                if x == d - 1:
                    if o == me and owner[nr, nc] != me:
                        front += 1
                elif x == d - 2 and (o == me) != (owner[nr, nc] == me):
                    front += 1
    return counts, front


@njit
def nb_window_into(board, r, c, heading, out):
    """`nb_window` writing into a preallocated k x k array (the batched observations use this)."""
    n = board.shape[0]
    k = out.shape[0]
    half = k // 2
    right = (heading + 1) % 4
    for i in range(k):
        f = half - i
        for j in range(k):
            s = j - half
            out[i, j] = board[(r + f * DR[heading] + s * DR[right]) % n,
                              (c + f * DC[heading] + s * DC[right]) % n]


#: window channels
TRAILS, OPPONENT_HEADS, OPPONENT_NEXT = 0, 1, 2
CHANNELS = 3


@njit
def _to_window(n, k, r0, c0, h0, r, c):
    """Window coordinates (i, j) of board cell (r, c) for a head at (r0, c0) facing h0, or (-1, -1)."""
    dr = (r - r0) % n
    dc = (c - c0) % n
    if dr > n // 2:
        dr -= n
    if dc > n // 2:
        dc -= n
    right = (h0 + 1) % 4
    f = dr * DR[h0] + dc * DC[h0]          # projection on the heading
    s = dr * DR[right] + dc * DC[right]    # projection on the right-hand side
    half = k // 2
    i = half - f
    j = half + s
    if 0 <= i < k and 0 <= j < k:
        return i, j
    return -1, -1


@njit
def nb_rider_window(board, heads, heading, alive, i, out):
    """out (CHANNELS, k, k) = rider i's rotated window: trails, opponent heads, cells opponents can enter next."""
    n = board.shape[0]
    k = out.shape[1]
    r0, c0, h0 = heads[i, 0], heads[i, 1], heading[i]
    nb_window_into(board, r0, c0, h0, out[TRAILS])
    out[OPPONENT_HEADS] = 0
    out[OPPONENT_NEXT] = 0
    for j in range(alive.shape[0]):
        if j == i or not alive[j]:
            continue
        wi, wj = _to_window(n, k, r0, c0, h0, heads[j, 0], heads[j, 1])
        if wi >= 0:
            out[OPPONENT_HEADS, wi, wj] = 1
        for move in range(3):
            h = (heading[j] + TURN[move]) % 4
            r = (heads[j, 0] + DR[h]) % n
            c = (heads[j, 1] + DC[h]) % n
            if board[r, c] == 0:
                wi, wj = _to_window(n, k, r0, c0, h0, r, c)
                if wi >= 0:
                    out[OPPONENT_NEXT, wi, wj] = 1


@njit
def nb_window(board, r, c, heading, k):
    out = np.empty((k, k), np.uint8)
    nb_window_into(board, r, c, heading, out)
    return out


@njit
def nb_next_cells(board, heads, heading, alive, me):
    n = board.shape[0]
    mask = np.zeros((n, n), np.uint8)
    for i in range(alive.shape[0]):
        if i == me or not alive[i]:
            continue
        for move in range(3):
            h = (heading[i] + TURN[move]) % 4
            r = (heads[i, 0] + DR[h]) % n
            c = (heads[i, 1] + DC[h]) % n
            if board[r, c] == 0:
                mask[r, c] = 1
    return mask


@njit
def nb_move_features(board, heads, heading, alive, me):
    n = board.shape[0]
    out = np.zeros((3, 4), np.float32)
    contested = nb_next_cells(board, heads, heading, alive, me)
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r = (heads[me, 0] + DR[h]) % n
        c = (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            out[move, CRASH] = 1
            continue
        out[move, CONTESTED] = contested[r, c]
        board[r, c] = 1                       # the move, undone below: no board copy
        old_r, old_c = heads[me, 0], heads[me, 1]
        heads[me, 0] = r
        heads[me, 1] = c
        out[move, SPACE] = nb_space(board, r, c)
        out[move, TERRITORY] = nb_territory(board, heads, alive)[me]
        heads[me, 0] = old_r
        heads[me, 1] = old_c
        board[r, c] = 0
    return out
