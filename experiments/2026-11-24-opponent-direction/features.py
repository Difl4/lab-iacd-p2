"""Cheap facts about each of a rider's three moves, for a model of where the other riders go (24 Nov, Tiago: a fast
opponent model, not deep learning, so the search can afford it on every simulated move). The straight table
(agents/mcts/weights/straight_staff_open.json) predicts only whether a rider keeps straight and splits its turns
evenly; these facts say which way it turns."""
import numpy as np
from numba import njit

from agents.mcts.optimized import nb_uniform
from tron.encoding import DC, DR, TURN

RAY, WINDOW, REACH, BIG, AHEAD, BOX = 16, 2, 32, 128, 5, 4
FAR_AHEAD, FAR_BOX, PATH = 10, 8, 20
NAMES = ("straight", "straight after straight", "road ahead", "dead end", "free nearby", "room", "nearer a head",
         "straight, 3 free", "free where it heads", "big room", "turn to its last turn's side", "straight run",
         "free far ahead", "into a rider's path")
F = len(NAMES)


@njit
def _nearest_head(heads, alive, i, r, c, n):
    best = 10 ** 6
    for j in range(alive.shape[0]):
        if j != i and alive[j]:
            dr, dc = abs(heads[j, 0] - r), abs(heads[j, 1] - c)
            d = min(dr, n - dr) + min(dc, n - dc)
            if d < best:
                best = d
    return best


@njit
def move_features(board, heads, heading, alive, i, prev, mark, stamp, qr, qc, out, last_side=0, run=0):
    """out[m] = the facts of move m for rider i (prev: 0 its last move was straight, 1 a turn); returns the legal
    mask's count. mark (n x n int32) and stamp: the bounded fill's visited cells without clearing."""
    n = board.shape[0]
    legal = np.zeros(3, np.bool_)
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
        legal[m] = board[r, c] == 0
    k = legal.sum()
    here = _nearest_head(heads, alive, i, heads[i, 0], heads[i, 1], n)
    for m in range(3):
        for f in range(out.shape[1]):
            out[m, f] = 0.0
        if not legal[m]:
            continue
        h = (heading[i] + TURN[m]) % 4
        r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
        out[m, 0] = 1.0 if m == 0 else 0.0
        out[m, 1] = 1.0 if (m == 0 and prev == 0) else 0.0
        ray = 0
        while ray < RAY and board[(r + DR[h] * (ray + 1)) % n, (c + DC[h] * (ray + 1)) % n] == 0:
            ray += 1
        out[m, 2] = ray / RAY
        out[m, 3] = 1.0 if ray == 0 else 0.0
        free = 0
        for dr in range(-WINDOW, WINDOW + 1):
            for dc in range(-WINDOW, WINDOW + 1):
                free += board[(r + dr) % n, (c + dc) % n] == 0
        out[m, 4] = free / (2 * WINDOW + 1) ** 2
        stamp += 1                                   # the room: a fill from the new cell, stopped at REACH cells
        mark[r, c] = stamp
        mark[heads[i, 0], heads[i, 1]] = stamp
        qr[0], qc[0] = r, c
        tail, head = 1, 0
        while head < tail and tail < REACH:
            x, y = qr[head], qc[head]
            head += 1
            for d in range(4):
                xx, yy = (x + DR[d]) % n, (y + DC[d]) % n
                if board[xx, yy] == 0 and mark[xx, yy] != stamp and tail < REACH:
                    mark[xx, yy] = stamp
                    qr[tail], qc[tail] = xx, yy
                    tail += 1
        out[m, 5] = tail / REACH
        out[m, 6] = float(here - _nearest_head(heads, alive, i, r, c, n))   # +1 nearer, -1 farther
        out[m, 7] = 1.0 if (m == 0 and k == 3) else 0.0
        free = 0                                     # a box AHEAD cells on in the move's direction
        cr, cc = r + DR[h] * AHEAD, c + DC[h] * AHEAD
        for dr in range(-BOX, BOX + 1):
            for dc in range(-BOX, BOX + 1):
                free += board[(cr + dr) % n, (cc + dc) % n] == 0
        out[m, 8] = free / (2 * BOX + 1) ** 2
        stamp += 1                                   # the room again, up to BIG cells
        mark[r, c] = stamp
        mark[heads[i, 0], heads[i, 1]] = stamp
        qr[0], qc[0] = r, c
        tail, head = 1, 0
        while head < tail and tail < BIG:
            x, y = qr[head], qc[head]
            head += 1
            for d in range(4):
                xx, yy = (x + DR[d]) % n, (y + DC[d]) % n
                if board[xx, yy] == 0 and mark[xx, yy] != stamp and tail < BIG:
                    mark[xx, yy] = stamp
                    qr[tail], qc[tail] = xx, yy
                    tail += 1
        out[m, 9] = tail / BIG
        out[m, 10] = 1.0 if (m != 0 and m == last_side) else 0.0       # its own history: the side it last turned
        out[m, 11] = min(run, 20) / 20.0 if m == 0 else 0.0
        free = 0                                     # the open field FAR_AHEAD on
        cr, cc = r + DR[h] * FAR_AHEAD, c + DC[h] * FAR_AHEAD
        for dr in range(-FAR_BOX, FAR_BOX + 1):
            for dc in range(-FAR_BOX, FAR_BOX + 1):
                free += board[(cr + dr) % n, (cc + dc) % n] == 0
        out[m, 12] = free / (2 * FAR_BOX + 1) ** 2
        hit = 0.0                                    # the new cell on another rider's road ahead, within PATH
        for j in range(alive.shape[0]):
            if j == i or not alive[j]:
                continue
            for s in range(1, PATH + 1):
                if (heads[j, 0] + DR[heading[j]] * s) % n == r and (heads[j, 1] + DC[heading[j]] * s) % n == c:
                    hit = 1.0
                    break
        out[m, 13] = hit
    return k, stamp


@njit
def probabilities(w, feats, legal_count, out):
    """The model: P(move) proportional to exp(w . facts) over the legal moves (a legal move has facts set)."""
    best = -1e300
    for m in range(3):
        out[m] = -1e300
    for m in range(3):
        if feats[m, 5] > 0:                          # room >= 1 cell: the move is legal
            s = 0.0
            for f in range(w.shape[0]):
                s += w[f] * feats[m, f]
            out[m] = s
            if s > best:
                best = s
    total = 0.0
    for m in range(3):
        if out[m] > -1e299:
            out[m] = np.exp(out[m] - best)
            total += out[m]
        else:
            out[m] = 0.0
    for m in range(3):
        out[m] /= total


CHEAP = ("straight", "straight after straight", "road ahead", "dead end", "straight, 3 free",
         "turn to its last turn's side", "straight run", "into a rider's path")


@njit
def cheap_moves(board, heads, heading, alive, me, rng, moves, w, prev, last_side, run):
    """Every opponent's move drawn from the model on the CHEAP facts only (no fill, no box), each with one uniform
    draw (agents.mcts.optimized.nb_uniform on rng). prev, last_side and run are each rider's previous move, last turn's side and straight run."""
    n = board.shape[0]
    p = np.empty(3)
    for i in range(alive.shape[0]):
        moves[i] = 0
        if i == me or not alive[i]:
            continue
        k = 0
        legal = np.zeros(3, np.bool_)
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            legal[m] = board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0
            k += legal[m]
        if k == 0:
            continue
        best = -1e300
        for m in range(3):
            if not legal[m]:
                p[m] = -1e300
                continue
            h = (heading[i] + TURN[m]) % 4
            r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
            ray = 0
            while ray < RAY and board[(r + DR[h] * (ray + 1)) % n, (c + DC[h] * (ray + 1)) % n] == 0:
                ray += 1
            hit = 0.0
            for j in range(alive.shape[0]):
                if j == i or not alive[j]:
                    continue
                dr = (r - heads[j, 0]) % n
                dc = (c - heads[j, 1]) % n
                hj = heading[j]
                s = dr if hj == 2 else (n - dr) % n if hj == 0 else dc if hj == 1 else (n - dc) % n
                along = (dc == 0) if (hj == 0 or hj == 2) else (dr == 0)
                if along and 1 <= s <= PATH:
                    hit = 1.0
            f = (1.0 if m == 0 else 0.0, 1.0 if (m == 0 and prev[i] == 0) else 0.0, ray / RAY,
                 1.0 if ray == 0 else 0.0, 1.0 if (m == 0 and k == 3) else 0.0,
                 1.0 if (m != 0 and m == last_side[i]) else 0.0, min(run[i], 20) / 20.0 if m == 0 else 0.0, hit)
            s = 0.0
            for q in range(8):
                s += w[q] * f[q]
            p[m] = s
            if s > best:
                best = s
        total = 0.0
        for m in range(3):
            p[m] = np.exp(p[m] - best) if legal[m] else 0.0
            total += p[m]
        u = nb_uniform(rng) * total
        moves[i] = 0
        for m in range(3):
            if legal[m]:
                moves[i] = m
                u -= p[m]
                if u < 0:
                    break
