"""Numba twin of `tron.standard.features`."""

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit

CRASH, CONTESTED, SPACE, TERRITORY = 0, 1, 2, 3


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
            nr = (cr + DR[k]) % n
            nc = (cc + DC[k]) % n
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
            nr = (r + DR[k]) % n
            nc = (c + DC[k]) % n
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
    counts = np.zeros(R, np.int32)
    for r in range(n):
        for c in range(n):
            if dist[r, c] > 0 and owner[r, c] >= 0:
                counts[owner[r, c]] += 1
    return counts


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
