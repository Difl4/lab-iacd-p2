"""Bitboard twins of space and territory, for n = 128.

Numba: a board is (128, 2) uint64, cell (r, c) at word c >> 6, bit c & 63; only rows next to a
non-empty frontier are touched each wave. Python: the board is one 16384-bit int, bit r*128 + c.
"""

import numpy as np
from tron.optimized._jit import njit

N = 128
ONE = np.uint64(1)
S63 = np.uint64(63)
S1 = np.uint64(1)


def pack(board):
    """uint8 (128, 128) -> uint64 (128, 2); 1 = free."""
    free = np.packbits(board == 0, axis=1, bitorder="little")
    return free.view("<u8").reshape(N, 2).copy()


@njit(inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit
def nbb_space(free, r, c):
    reach = np.zeros((N, 2), np.uint64)
    front = np.zeros((N, 2), np.uint64)
    nxt = np.zeros((N, 2), np.uint64)
    act = np.zeros(N, np.bool_)
    nact = np.zeros(N, np.bool_)
    front[r, c >> 6] = ONE << np.uint64(c & 63)
    reach[r, c >> 6] = front[r, c >> 6]
    act[r] = True
    count = 0
    while True:
        any_ = False
        for row in range(N):
            up, dn = (row - 1) % N, (row + 1) % N
            if not (act[row] or act[up] or act[dn]):
                nact[row] = False
                continue
            lo, hi = front[row, 0], front[row, 1]
            e_lo = (lo << S1) | (hi >> S63)
            e_hi = (hi << S1) | (lo >> S63)
            w_lo = (lo >> S1) | (hi << S63)
            w_hi = (hi >> S1) | (lo << S63)
            n_lo = (e_lo | w_lo | front[up, 0] | front[dn, 0]) & free[row, 0] & ~reach[row, 0]
            n_hi = (e_hi | w_hi | front[up, 1] | front[dn, 1]) & free[row, 1] & ~reach[row, 1]
            nxt[row, 0] = n_lo
            nxt[row, 1] = n_hi
            nact[row] = (n_lo | n_hi) != 0
            if nact[row]:
                any_ = True
                count += _popcount(n_lo) + _popcount(n_hi)
        if not any_:
            return count
        for row in range(N):
            if nact[row] or act[row]:
                reach[row, 0] |= nxt[row, 0]
                reach[row, 1] |= nxt[row, 1]
                front[row, 0] = nxt[row, 0]
                front[row, 1] = nxt[row, 1]
            act[row] = nact[row]
            nxt[row, 0] = 0
            nxt[row, 1] = 0


@njit
def nbb_territory(free, heads, alive):
    """Labels 0..R-1 are riders, label R is 'nobody' (a tie, and everything reached through it)."""
    R = alive.shape[0]
    L = R + 1
    front = np.zeros((L, N, 2), np.uint64)
    nxt = np.zeros((L, N, 2), np.uint64)
    act = np.zeros((L, N), np.bool_)
    lact = np.zeros(L, np.bool_)
    visited = np.zeros((N, 2), np.uint64)
    once = np.zeros((N, 2), np.uint64)
    twice = np.zeros((N, 2), np.uint64)
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            bit = ONE << np.uint64(c & 63)
            w = c >> 6
            if visited[r, w] & bit:            # two heads on one cell: nobody's
                for j in range(R):
                    front[j, r, w] &= ~bit
                front[R, r, w] |= bit
                act[R, r] = True
                lact[R] = True
            else:
                front[i, r, w] |= bit
                act[i, r] = True
                lact[i] = True
            visited[r, w] |= bit
    counts = np.zeros(R, np.int32)
    while True:
        any_ = False
        for lab in range(L):
            if not lact[lab]:
                continue
            for row in range(N):
                up, dn = (row - 1) % N, (row + 1) % N
                if not (act[lab, row] or act[lab, up] or act[lab, dn]):
                    continue
                lo, hi = front[lab, row, 0], front[lab, row, 1]
                for w in range(2):
                    if w == 0:
                        h = (lo << S1) | (hi >> S63) | (lo >> S1) | (hi << S63)
                    else:
                        h = (hi << S1) | (lo >> S63) | (hi >> S1) | (lo << S63)
                    e = (h | front[lab, up, w] | front[lab, dn, w]) & free[row, w] & ~visited[row, w]
                    if e:
                        nxt[lab, row, w] = e
                        twice[row, w] |= once[row, w] & e
                        once[row, w] |= e
                        any_ = True
        if not any_:
            return counts
        for lab in range(L):
            lact[lab] = False
            for row in range(N):
                a = False
                for w in range(2):
                    e = nxt[lab, row, w]
                    nxt[lab, row, w] = 0
                    if lab < R:
                        e &= ~twice[row, w]
                        counts[lab] += _popcount(e)
                    else:
                        e |= twice[row, w]
                    front[lab, row, w] = e
                    if e:
                        a = True
                act[lab, row] = a
                if a:
                    lact[lab] = True
        for row in range(N):
            for w in range(2):
                if twice[row, w] and not act[R, row]:
                    act[R, row] = True
                    lact[R] = True
                visited[row, w] |= once[row, w]
                once[row, w] = 0
                twice[row, w] = 0


# --- pure Python big-int bitboard -----------------------------------------------------------------

FULL = (1 << (N * N)) - 1
COL0 = sum(1 << (r * N) for r in range(N))
COL127 = COL0 << (N - 1)
ROW0 = (1 << N) - 1
TOPSHIFT = N * N - N


def pack_int(board):
    free = np.packbits(board == 0, axis=None, bitorder="little")
    return int.from_bytes(free.tobytes(), "little")


def pyb_space(free, r, c):
    front = 1 << (int(r) * N + int(c))   # a NumPy int would overflow
    reach = front
    count = 0
    while front:
        east = ((front << 1) & ~COL0 & FULL) | ((front & COL127) >> (N - 1))
        west = ((front >> 1) & ~COL127) | ((front & COL0) << (N - 1))
        north = (front >> N) | ((front & ROW0) << TOPSHIFT)
        south = ((front << N) & FULL) | (front >> TOPSHIFT)
        front = (east | west | north | south) & free & ~reach
        reach |= front
        count += front.bit_count()
    return count


# --- tuned versions: BFS without integer division, bitboard visiting only rows near the frontier ---

@njit
def nbt_space(board, r, c):
    """BFS as nb_space, but wrapping by comparison instead of %."""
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
        up = cr - 1 if cr > 0 else n - 1
        dn = cr + 1 if cr < n - 1 else 0
        lf = cc - 1 if cc > 0 else n - 1
        rt = cc + 1 if cc < n - 1 else 0
        for k in range(4):
            if k == 0:
                nr, nc = up, cc
            elif k == 1:
                nr, nc = cr, rt
            elif k == 2:
                nr, nc = dn, cc
            else:
                nr, nc = cr, lf
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = True
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
    return tail - 1


@njit
def nbt_territory(board, heads, alive):
    """BFS as nb_territory, but wrapping by comparison instead of %."""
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
    counts = np.zeros(R, np.int32)
    head = 0
    while head < tail:
        r, c = qr[head], qc[head]
        head += 1
        d = dist[r, c] + 1
        o = owner[r, c]
        up = r - 1 if r > 0 else n - 1
        dn = r + 1 if r < n - 1 else 0
        lf = c - 1 if c > 0 else n - 1
        rt = c + 1 if c < n - 1 else 0
        for k in range(4):
            if k == 0:
                nr, nc = up, c
            elif k == 1:
                nr, nc = r, rt
            elif k == 2:
                nr, nc = dn, c
            else:
                nr, nc = r, lf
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
    for i in range(tail):
        r, c = qr[i], qc[i]
        if dist[r, c] > 0 and owner[r, c] >= 0:
            counts[owner[r, c]] += 1
    return counts


M = N - 1


@njit(inline="always")
def _expand(front, free, seen, row, w):
    up, dn = (row - 1) & M, (row + 1) & M
    lo, hi = front[row, 0], front[row, 1]
    if w == 0:
        h = (lo << S1) | (hi >> S63) | (lo >> S1) | (hi << S63)
    else:
        h = (hi << S1) | (lo >> S63) | (hi >> S1) | (lo << S63)
    return (h | front[up, w] | front[dn, w]) & free[row, w] & ~seen[row, w]


@njit
def nbt2_space(free, r, c):
    """Bitboard flood fill visiting only the rows next to the frontier."""
    reach = np.zeros((N, 2), np.uint64)
    front = np.zeros((N, 2), np.uint64)
    nxt = np.zeros((N, 2), np.uint64)
    act = np.empty(N, np.int32)
    cand = np.empty(N, np.int32)
    stamp = np.zeros(N, np.int32)
    front[r, c >> 6] = ONE << np.uint64(c & 63)
    reach[r, c >> 6] = front[r, c >> 6]
    act[0] = r
    na, count, wave = 1, 0, 0
    while na:
        wave += 1
        nc = 0
        for i in range(na):
            for d in (M, 0, 1):
                row = (act[i] + d) & M
                if stamp[row] != wave:
                    stamp[row] = wave
                    cand[nc] = row
                    nc += 1
        for i in range(nc):
            row = cand[i]
            nxt[row, 0] = _expand(front, free, reach, row, 0)
            nxt[row, 1] = _expand(front, free, reach, row, 1)
        for i in range(na):
            front[act[i], 0] = 0
            front[act[i], 1] = 0
        na = 0
        for i in range(nc):
            row = cand[i]
            lo, hi = nxt[row, 0], nxt[row, 1]
            if lo | hi:
                front[row, 0] = lo
                front[row, 1] = hi
                reach[row, 0] |= lo
                reach[row, 1] |= hi
                count += _popcount(lo) + _popcount(hi)
                act[na] = row
                na += 1
    return count


@njit
def nbt2_territory(free, heads, alive):
    """Bitboard multi-source BFS; label R is 'nobody'. Only rows next to a label's frontier are visited."""
    R = alive.shape[0]
    L = R + 1
    front = np.zeros((L, N, 2), np.uint64)
    nxt = np.zeros((L, N, 2), np.uint64)
    act = np.empty((L, N), np.int32)
    na = np.zeros(L, np.int32)
    cand = np.empty((L, N), np.int32)
    ncand = np.zeros(L, np.int32)
    stamp = np.zeros(N, np.int64)
    tstamp = np.zeros(N, np.int64)
    touched = np.empty(N, np.int32)
    visited = np.zeros((N, 2), np.uint64)
    once = np.zeros((N, 2), np.uint64)
    twice = np.zeros((N, 2), np.uint64)
    seed_owner = np.full((N, N), -1, np.int32)
    for i in range(R):                       # seeds; two heads on one cell make it nobody's
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            seed_owner[r, c] = i if seed_owner[r, c] == -1 else R
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            lab = seed_owner[r, c]
            if lab < 0:
                continue
            seed_owner[r, c] = -1
            bit = ONE << np.uint64(c & 63)
            if front[lab, r, 0] == 0 and front[lab, r, 1] == 0:
                act[lab, na[lab]] = r
                na[lab] += 1
            front[lab, r, c >> 6] |= bit
            visited[r, c >> 6] |= bit
    counts = np.zeros(R, np.int32)
    tick = 0
    while True:
        nt = 0
        any_ = False
        for lab in range(L):
            tick += 1
            k = 0
            for i in range(na[lab]):
                for d in (M, 0, 1):
                    row = (act[lab, i] + d) & M
                    if stamp[row] != tick:
                        stamp[row] = tick
                        cand[lab, k] = row
                        k += 1
            ncand[lab] = k
            for i in range(k):
                row = cand[lab, i]
                for w in range(2):
                    e = _expand(front[lab], free, visited, row, w)
                    nxt[lab, row, w] = e
                    if e:
                        any_ = True
                        twice[row, w] |= once[row, w] & e
                        once[row, w] |= e
        if not any_:
            return counts
        tick += 1
        for lab in range(L):                 # rows any label reached: for the nobody pass and reset
            for i in range(ncand[lab]):
                row = cand[lab, i]
                if tstamp[row] != tick and (nxt[lab, row, 0] | nxt[lab, row, 1]):
                    tstamp[row] = tick
                    touched[nt] = row
                    nt += 1
        for lab in range(L):
            for i in range(na[lab]):
                front[lab, act[lab, i], 0] = 0
                front[lab, act[lab, i], 1] = 0
            na[lab] = 0
        for lab in range(R):
            for i in range(ncand[lab]):
                row = cand[lab, i]
                lo = nxt[lab, row, 0] & ~twice[row, 0]
                hi = nxt[lab, row, 1] & ~twice[row, 1]
                nxt[lab, row, 0] = 0
                nxt[lab, row, 1] = 0
                if lo | hi:
                    front[lab, row, 0] = lo
                    front[lab, row, 1] = hi
                    counts[lab] += _popcount(lo) + _popcount(hi)
                    act[lab, na[lab]] = row
                    na[lab] += 1
        for i in range(ncand[R]):            # nobody's own expansion, then every tie
            row = cand[R, i]
            front[R, row, 0] = nxt[R, row, 0]
            front[R, row, 1] = nxt[R, row, 1]
            nxt[R, row, 0] = 0
            nxt[R, row, 1] = 0
        for i in range(nt):
            row = touched[i]
            front[R, row, 0] |= twice[row, 0]
            front[R, row, 1] |= twice[row, 1]
        tick += 1
        for i in range(nt):
            row = touched[i]
            if (front[R, row, 0] | front[R, row, 1]) and stamp[row] != tick:
                stamp[row] = tick
                act[R, na[R]] = row
                na[R] += 1
            visited[row, 0] |= once[row, 0]
            visited[row, 1] |= once[row, 1]
            once[row, 0] = 0
            once[row, 1] = 0
            twice[row, 0] = 0
            twice[row, 1] = 0
