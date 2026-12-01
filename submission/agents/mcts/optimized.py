"""Numba twin of agents/mcts/standard.py: the same tree, the same random stream, the same moves."""

import math

import numpy as np

from submission.tron.encoding import DC, DR, TURN
from submission.tron.optimized._jit import atomic_add, atomic_cas, njit, prange
from submission.tron.optimized.features import CHANNELS, _neighbour, nb_rider_window, nb_territory
from submission.tron.optimized.fill import nb_fill_move, nb_isolated
from submission.tron.optimized.rules import nb_step
from submission.agents.mcts.value import learned_value
from submission.agents.mcts.student import student_value

from submission.agents.mcts.standard import LEAF_LIFE, LEAF_TERRITORY, LIFE_BASE, LIFE_OWNED

CHILD, VISITS, VALUE, META, RNG, PRIOR = range(6)
NODES, ITERATIONS = 0, 1

EXPLORE = 0.5
RANK_WEIGHT = 0.5
POLICY_ITERATIONS = 48

_UNIT = 1.0 / 9007199254740992.0


@njit
def _alloc(capacity, seed):
    child = np.full((capacity, 3), -1, np.int32)
    visits = np.zeros(capacity, np.int64)
    value = np.zeros(capacity, np.float64)
    meta = np.zeros(2, np.int64)
    meta[0] = 1
    rng = np.zeros(1, np.uint64)
    rng[0] = seed
    prior = np.full((capacity, 3), -1, np.float32)
    return child, visits, value, meta, rng, prior


def new_tree(capacity, seed):
    return _alloc(capacity, np.uint64(seed))


@njit
def nb_uniform(rng):
    s = rng[0] + np.uint64(0x9E3779B97F4A7C15)    # uint64 throughout: mixed with int64, Numba goes float
    rng[0] = s
    z = (s ^ (s >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.float64(z >> np.uint64(11)) * _UNIT


@njit
def nb_opponent_moves(board, heads, heading, alive, me, rng, moves):
    n = board.shape[0]
    for i in range(alive.shape[0]):
        moves[i] = 0
        if i == me or not alive[i]:
            continue
        free = 0
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                free += 1
        k = int(nb_uniform(rng) * free)
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                if k == 0:
                    moves[i] = m
                    break
                k -= 1


@njit
def nb_wall_bucket(board, r, c, h):
    """standard.wall_bucket(standard.wall_ahead(...)): the table's last axis for the free cells straight ahead."""
    n = board.shape[0]
    d = 0
    while d < 9 and board[(r + DR[h] * (d + 1)) % n, (c + DC[h] * (d + 1)) % n] == 0:
        d += 1
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


@njit
def nb_history_step(hist, i, move):
    """standard.history_step."""
    if move == 0:
        hist[i, 0] += 1
    else:
        hist[i, 3] = hist[i, 0] if hist[i, 1] != 0 else -1
        hist[i, 0] = 0
        hist[i, 2] = hist[i, 1]
        hist[i, 1] = move


@njit
def nb_ladder_move(board, heads, heading, i, hist, ladder, u, shift=None):
    """standard.ladder_move."""
    n = board.shape[0]
    mask = 0
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
            mask |= 1 << m
    if mask == 0 or mask == 1 or mask == 2 or mask == 4:
        return -1
    d = 0
    if mask & 1:
        while d < 9 and board[(heads[i, 0] + DR[heading[i]] * (d + 1)) % n,
                              (heads[i, 1] + DC[heading[i]] * (d + 1)) % n] == 0:
            d += 1
    w = 0 if d == 0 else 1 if d == 1 else 2 if d == 2 else 3 if d <= 4 else 4 if d <= 8 else 5
    sides = np.zeros(2, np.int64)
    for k in range(2):
        h = (heading[i] + TURN[k + 1]) % 4
        e = 0
        while e < 9 and board[(heads[i, 0] + DR[h] * (e + 1)) % n, (heads[i, 1] + DC[h] * (e + 1)) % n] == 0:
            e += 1
        sides[k] = 0 if e <= 1 else 1 if e == 2 else 2 if e <= 4 else 3 if e <= 8 else 4
    run, side1, side2, prun = hist[i, 0], hist[i, 1], hist[i, 2], hist[i, 3]
    rb = 0 if run == 0 else 1 if run == 1 else 2 if run == 2 else 3 if run <= 4 else 4 if run <= 8 else 5 if run <= 16 else 6
    before = 0 if side2 == 0 else 1 if side2 == side1 else 2
    gap = 0
    if prun >= 0:
        g = run - prun
        gap = 1 if g <= -3 else 2 if g == -2 else 3 if g == -1 else 4 if g == 0 else 5 if g == 1 else 6
    mirrored = side1 == 2
    left, right = (mask >> 1) & 1, (mask >> 2) & 1
    key = (mask & 1) | (right << 1) | (left << 2) if mirrored else mask
    o1, o2 = (2, 1) if mirrored else (1, 2)
    turned = 1 if side1 != 0 else 0
    sl, sr = (sides[1], sides[0]) if mirrored else (sides[0], sides[1])
    p0 = ladder[key, w, sl, sr, rb, turned, before, gap, 0]
    p1 = ladder[key, w, sl, sr, rb, turned, before, gap, 1]
    p2 = ladder[key, w, sl, sr, rb, turned, before, gap, 2]
    if shift is not None:
        p0 *= shift[i, 0]
        p1 *= shift[i, 1]
        p2 *= shift[i, 2]
    total = 0.0
    if mask & 1:
        total += p0
    if (mask >> o1) & 1:
        total += p1
    if (mask >> o2) & 1:
        total += p2
    x = u * total
    last = 0
    if mask & 1:
        last = 0
        x -= p0
        if x < 0:
            return 0
    if (mask >> o1) & 1:
        last = o1
        x -= p1
        if x < 0:
            return o1
    if (mask >> o2) & 1:
        last = o2
        x -= p2
        if x < 0:
            return o2
    return last


STEER_EPS = 1e-4     # a band's probability floor: a cell off the forecast leaves the table's own odds


@njit
def nb_steer_band(depth):
    """The forecast band of a cell entered `depth` turns below the root (agents.mcts.exploit.BANDS); -1 past it."""
    return (0 if depth <= 1 else 1 if depth <= 5 else 2 if depth <= 10 else 3 if depth <= 20 else 4 if depth <= 40
            else 5 if depth <= 80 else -1)


@njit
def nb_opponent_moves_net(board, heads, heading, alive, me, rng, moves, weights, crop, radius, chosen, straight=None, prev=None,
                          ladder=None, hist=None, shift=None, steer=None, steer_beta=1.0, depth=0, steer_on=None):
    """steer (R, bands, n, n), forecast maps made at the root (agents.mcts.exploit): an opponent with a choice draws
    its move from the table's odds (or even odds) times (STEER_EPS + its band's value at the cell the move enters) **
    steer_beta, the band of `depth`, the turn being simulated below the root. steer_on (R, bands) bool: the riders and
    bands with a map; the others draw by the table alone, without reading the maps."""
    n = board.shape[0]
    free = np.empty(3, np.int64)
    band = nb_steer_band(depth) if steer is not None else -1
    w = np.empty(3, np.float64)
    for i in range(alive.shape[0]):
        moves[i] = 0
        if i == me or not alive[i]:
            continue
        k = 0
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                free[k] = m
                k += 1
        u = nb_uniform(rng)
        if k == 0:
            continue
        dr = abs(heads[i, 0] - heads[me, 0])
        dc = abs(heads[i, 1] - heads[me, 1])
        if chosen[i] or max(min(dr, n - dr), min(dc, n - dc)) <= radius:
            p = nb_net_policy(weights, nb_net_input(board, heads, heading, alive, i, crop))
            total = 0.0
            for j in range(k):
                total += np.float64(p[free[j]])
            x = u * total
            moves[i] = free[k - 1]
            for j in range(k):
                x -= np.float64(p[free[j]])
                if x < 0:
                    moves[i] = free[j]
                    break
        elif ladder is not None and k > 1:
            moves[i] = nb_ladder_move(board, heads, heading, i, hist, ladder, u, shift)
        elif steer is not None and band >= 0 and k > 1 and (steer_on is None or steer_on[i, band]):
            p = -1.0
            if straight is not None and free[0] == 0:
                row = prev[i] + (2 * i if straight.shape[0] > 2 else 0)
                p = straight[row, k - 2, nb_wall_bucket(board, heads[i, 0], heads[i, 1], heading[i])]
            total = 0.0
            for j in range(k):
                base = 1.0 / k if p < 0 else (p if j == 0 else (1.0 - p) / (k - 1))
                h = (heading[i] + TURN[free[j]]) % 4
                q = np.float64(steer[i, band, (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n])
                w[j] = base * ((STEER_EPS + q) if steer_beta == 1.0 else (STEER_EPS + q) ** steer_beta)
                total += w[j]
            x = u * total
            moves[i] = free[k - 1]
            for j in range(k):
                x -= w[j]
                if x < 0:
                    moves[i] = free[j]
                    break
        elif straight is not None and k > 1 and free[0] == 0:
            row = prev[i] + (2 * i if straight.shape[0] > 2 else 0)
            p = straight[row, k - 2, nb_wall_bucket(board, heads[i, 0], heads[i, 1], heading[i])]
            if u < p:
                moves[i] = 0
            else:
                moves[i] = free[1 + int((u - p) / (1.0 - p) * (k - 1))]
        else:
            moves[i] = free[int(u * k)]


@njit
def nb_torus_distance(n, r0, c0, r1, c1):
    dr, dc = abs(r0 - r1), abs(c0 - c1)
    return min(dr, n - dr) + min(dc, n - dc)


@njit
def nb_hostile_moves(board, heads, heading, alive, me, rng, moves, hostile, p):
    """standard.hostile_moves."""
    n = board.shape[0]
    for i in range(alive.shape[0]):
        if i == me or not alive[i] or not hostile[i]:
            continue
        if nb_uniform(rng) >= p:
            continue
        best, best_d = -1, 0
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
            if board[r, c] == 0:
                d = nb_torus_distance(n, r, c, heads[me, 0], heads[me, 1])
                if best < 0 or d < best_d:
                    best, best_d = m, d
        if best >= 0:
            moves[i] = best


@njit
def nb_rollout_move(board, heads, heading, me, u):
    """standard.rollout_move."""
    n = board.shape[0]
    safe = np.empty(3, np.int64)
    free = np.empty(3, np.int64)
    ks, kf = 0, 0
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        free[kf] = m
        kf += 1
        for d in range(4):
            if board[(r + DR[d]) % n, (c + DC[d]) % n] == 0:
                safe[ks] = m
                ks += 1
                break
    if ks > 0:
        return safe[int(u * ks)]
    if kf > 0:
        return free[int(u * kf)]
    return 0


@njit
def nb_simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs, shift,
                           hostile, hostile_p, modelled, steer=None, steer_beta=1.0, depth=0, steer_on=None):
    """standard.simulated_opponents; steer, steer_beta, depth: nb_opponent_moves_net's."""
    if modelled:
        nb_opponent_moves_net(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs,
                              shift, steer, steer_beta, depth, steer_on)
    else:
        nb_opponent_moves(b, hd, hg, al, me, rng, moves)
    if hostile_p > 0:
        nb_hostile_moves(b, hd, hg, al, me, rng, moves, hostile, hostile_p)


@njit
def nb_nearest_reachable(board, heads, alive, me, k):
    n = board.shape[0]
    R = alive.shape[0]
    dist = np.full((n, n), -1, np.int32)
    q = np.empty(n * n, np.int32)
    dist[heads[me, 0], heads[me, 1]] = 0
    q[0] = heads[me, 0] * n + heads[me, 1]
    first, tail = 0, 1
    while first < tail:
        r, c = q[first] // n, q[first] % n
        first += 1
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q[tail] = rr * n + cc
                tail += 1
    steps = np.full(R, -1, np.int64)
    for i in range(R):
        if i == me or not alive[i]:
            continue
        for d in range(4):
            v = dist[(heads[i, 0] + DR[d]) % n, (heads[i, 1] + DC[d]) % n]
            if v >= 0 and (steps[i] < 0 or v + 1 < steps[i]):
                steps[i] = v + 1
    chosen = np.zeros(R, np.bool_)
    for _ in range(k):
        best = -1
        for i in range(R):
            if steps[i] >= 0 and not chosen[i] and (best < 0 or steps[i] < steps[best]):
                best = i
        if best < 0:
            break
        chosen[best] = True
    return chosen


@njit
def nb_select(child, visits, value, node):
    for a in range(3):
        if child[node, a] < 0:
            return a
    log_n = math.log(visits[node])
    best, best_score = 0, -1.0
    for a in range(3):
        c = child[node, a]
        score = value[c] / visits[c] + EXPLORE * math.sqrt(log_n / visits[c])
        if score > best_score:
            best, best_score = a, score
    return best


@njit
def nb_select_puct(child, visits, value, prior, node, puct):
    parent = visits[node]
    fpu = value[node] / parent if parent > 0 else 0.5
    root_n = math.sqrt(max(1, parent))
    best, best_score = 0, -math.inf
    for a in range(3):
        c = child[node, a]
        if c < 0:
            q, n = fpu, 0
        else:
            q, n = value[c] / visits[c], visits[c]
        score = q + puct * np.float64(prior[node, a]) * root_n / (1 + n)
        if score > best_score:
            best, best_score = a, score
    return best


@njit
def nb_select_puct_shared(child, visits, value, prior, node, puct):
    """nb_select_puct in a tree that other workers search at the same time (nb_shared_search_net): a worker adds its
    visit to every node on its way down and the value only on its way back, so a node another worker is inside counts
    as visited and lost (value 0) until it backs up, and the workers spread out. The parent's count leaves out this
    worker's own visit, so one worker selects exactly as nb_select_puct; others' in-flight visits lower the fpu."""
    parent = visits[node] - 1
    fpu = value[node] / parent if parent > 0 else 0.5
    root_n = math.sqrt(max(1, parent))
    best, best_score = 0, -math.inf
    for a in range(3):
        c = child[node, a]
        if c < 0:
            q, n = fpu, 0
        else:
            n = visits[c]
            q = value[c] / n if n > 0 else fpu
        score = q + puct * np.float64(prior[node, a]) * root_n / (1 + n)
        if score > best_score:
            best, best_score = a, score
    return best


@njit
def nb_death_value(alive, death, start_alive, me, turn, n0):
    better, tied = 0, 0
    for i in range(alive.shape[0]):
        if not start_alive[i]:
            continue
        if alive[i]:
            better += 1
        elif death[i] == turn:
            tied += 1
    rank = better + (tied + 1) / 2
    return (n0 - rank) / (n0 - 1)


@njit
def nb_leaf_value(board, heads, alive, start_alive, me, n0):
    counts = nb_territory(board, heads, alive)
    mine = counts[me]
    better, others, total = 0.0, 0, 0.0
    for i in range(alive.shape[0]):
        if i == me or not alive[i]:
            continue
        others += 1
        total += counts[i]
        if counts[i] > mine:
            better += 1.0
        elif counts[i] == mine:
            better += 0.5
    rank_value = (n0 - 1 - better) / (n0 - 1)
    mean = total / others
    share = 0.5 if mine + mean == 0 else mine / (mine + mean)
    return RANK_WEIGHT * rank_value + (1 - RANK_WEIGHT) * share


@njit
def nb_front_territory(board, heads, alive):
    """front_territory in one breadth-first fill, as nb_territory computes territory, with walls marked in the map and
    owned and even counted during the fill (a tie at the same distance uncounts them).

    Each cell's distance and owner are packed in one int32 (-2 a wall, -1 not reached, else distance * 256 + owner +
    2, owner -2 a tie), so looking at a neighbour is one read. With the front marked during the fill (below) it takes
    ~1.9x nb_territory on 12-15-rider 128x128 positions, from ~2.35x with the int32 fill and a pass over the reached
    cells (experiments/2026-11-17-kept-space); equal to front_territory on 935 positions (tests/test_mcts_kept_space.py).

    The front is marked during the fill too, without a pass over the reached cells: every edge between two reached
    cells is looked at when its first end is taken off the queue, and an owner is final by then (a cell can only
    become a tie while the level above it is taken). So a cell is marked when it meets a free cell of another owner
    there, and when a cell becomes a tie, each owned cell next to it (heads too) is marked. A free cell is one at a
    distance >= 1; a head (distance 0) is trail. A cell is counted in its owner's front the first time it is marked,
    and uncounted if it becomes a tie afterwards."""
    n = board.shape[0]
    R = alive.shape[0]
    st = np.empty((n, n), np.int32)
    mark = np.zeros((n, n), np.bool_)               # in its owner's front
    for r in range(n):
        for c in range(n):
            st[r, c] = -2 if board[r, c] else -1
    qr = np.empty(n * n + R, np.int16)
    qc = np.empty(n * n + R, np.int16)
    owned = np.zeros(R, np.int64)
    even = np.zeros(R, np.int64)
    front = np.zeros(R, np.int64)
    tail = 0
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            if st[r, c] < 0:
                st[r, c] = i + 2                    # distance 0, owner i
            else:                                   # two heads on one cell
                st[r, c] = 0
            qr[tail] = r
            qc[tail] = c
            tail += 1
    head = 0
    while head < tail:
        r, c = np.int64(qr[head]), np.int64(qc[head])
        head += 1
        cell = st[r, c]
        here = cell >> 8
        d = here + 1
        code = cell & 255
        o = code - 2
        new = (d << 8) | code
        for k in range(4):
            nr, nc = _neighbour(r, c, k, n)
            x = st[nr, nc]
            if x == -1:
                st[nr, nc] = new
                if o >= 0:
                    owned[o] += 1
                    if ((nr + nc) & 1) == 0:
                        even[o] += 1
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
            elif x >= 0 and (x & 255) != code:      # reached by another owner (most edges: the same, skipped)
                w = (x & 255) - 2
                xd = x >> 8
                if xd == d:                         # a tie: (nr, nc) belongs to nobody now
                    if w >= 0:
                        owned[w] -= 1
                        if ((nr + nc) & 1) == 0:
                            even[w] -= 1
                        if mark[nr, nc]:
                            front[w] -= 1
                    st[nr, nc] = d << 8
                    for j in range(4):
                        zr, zc = _neighbour(nr, nc, j, n)
                        z = st[zr, zc]
                        if z >= 0 and (z & 255) >= 2 and not mark[zr, zc]:
                            mark[zr, zc] = True
                            front[(z & 255) - 2] += 1
                else:
                    if o >= 0 and xd >= 1 and not mark[r, c]:
                        mark[r, c] = True
                        front[o] += 1
                    if w >= 0 and here >= 1 and not mark[nr, nc]:
                        mark[nr, nc] = True
                        front[w] += 1
    return owned, front, even


@njit
def nb_life(owned, front, even):
    if front == 0:
        return float(min(owned, 2 * min(even, owned - even) + 1))
    return LIFE_OWNED * owned + LIFE_BASE


@njit
def nb_life_value(board, heads, alive, start_alive, me, n0):
    owned, front, even = nb_front_territory(board, heads, alive)
    mine = nb_life(owned[me], front[me], even[me])
    better, others, total = 0.0, 0, 0.0
    for i in range(alive.shape[0]):
        if i == me or not alive[i]:
            continue
        theirs = nb_life(owned[i], front[i], even[i])
        others += 1
        total += theirs
        if theirs > mine:
            better += 1.0
        elif theirs == mine:
            better += 0.5
    rank_value = (n0 - 1 - better) / (n0 - 1)
    mean = total / others
    share = 0.5 if mine + mean == 0 else mine / (mine + mean)
    return RANK_WEIGHT * rank_value + (1 - RANK_WEIGHT) * share


@njit
def _no_weights():
    one, two = np.zeros(1, np.float32), np.zeros((1, 1), np.float32)
    return two, one, two, one, two, one, two, one


@njit
def nb_search(tree, board, heads, heading, alive, me, iterations, leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0,
              rollout=0):
    nb_search_net(tree, board, heads, heading, alive, me, iterations, _no_weights(), 0, 0.0, 0, None, None, None, None,
                  None, None, leaf, hostile_k, hostile_p, rollout)


@njit(inline="always")
def _record_heads(hd, al, n, filled, n_filled):
    """After a step, the cells the living riders entered (each fills its new head cell); n_filled past the buffer
    when it is full (the leaf then scans the board instead)."""
    for i in range(al.shape[0]):
        if al[i]:
            if n_filled < filled.shape[0]:
                filled[n_filled] = hd[i, 0] * n + hd[i, 1]
            n_filled += 1
    return n_filled


@njit
def nb_search_net(tree, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0, value_net=None,
                  straight=None, prev=None, ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY, hostile_k=0,
                  hostile_p=0.0, rollout=0, student=None, fovea=None, shared=False, steer=None, steer_beta=1.0,
                  steer_on=None):
    """value_net (agents.mcts.value.load_value): leaves scored by the learned value instead of nb_leaf_value.
    shared: this call is one worker of nb_shared_search_net on a tree other workers search at the same time: visits
    added on the way down, values on the way back (the in-flight visits are the virtual loss), selection by
    nb_select_puct_shared, new nodes by an atomic count and a compare-and-swap on the child, every update atomic; the
    iterations counted once at the end. Off (every other caller), the code compiles as before.
    fovea (agents.mcts.fovea_root.search_args): our priors at every node from the foveated MLP (nb_fovea_prior)
    instead of the net (experiments/2026-11-20-root-prior).
    Without one, leaf picks it as in standard.search_net: nb_leaf_value (LEAF_TERRITORY) or nb_life_value (LEAF_LIFE).
    hostile_k, hostile_p and rollout as in standard.search_net. student (root board, frame place, first-layer base,
    then the weights' arrays, one flat tuple: a parallel search takes no nested tuple; agents.mcts.student): leaves
    scored by the student instead of any of these."""
    child, visits, value, meta, rng, prior = tree
    capacity = child.shape[0]
    flat = child.reshape(capacity * 3)                  # the child slots, for the compare-and-swap
    R = alive.shape[0]
    n0 = int(alive.sum())
    b, hd, hg = board.copy(), heads.copy(), heading.copy()
    al = alive.copy()
    death = np.full(R, -1, np.int32)
    moves = np.zeros(R, np.int32)
    path = np.zeros(min(capacity + 1, board.size + 1), np.int64)   # each node one more move of ours: one cell
    chosen = np.zeros(R, np.bool_)
    radius = opponents
    if opponents < 0:
        chosen = nb_nearest_reachable(board, heads, alive, me, -opponents)
        radius = -1
    root_prev = np.zeros(R, np.int32)
    if prev is not None:
        root_prev[:] = prev
    pv = root_prev.copy()
    root_hist = np.zeros((R, 4), np.int32)
    root_hist[:, 3] = -1
    if hist is not None:
        root_hist[:] = hist
    hs = root_hist.copy()
    hostile = np.zeros(R, np.bool_)
    hp = 0.0
    if hostile_k > 0 and hostile_p > 0:
        hostile = nb_nearest_reachable(board, heads, alive, me, hostile_k)
        hp = hostile_p
    modelled = opponents != 0 or straight is not None or ladder is not None
    filled = np.zeros(4096, np.int32)               # the cells filled below the root this iteration (the student's)
    for _ in range(iterations):
        b[:] = board
        hd[:] = heads
        hg[:] = heading
        al[:] = alive
        death[:] = -1
        pv[:] = root_prev
        hs[:] = root_hist
        n_filled = 0
        turn, node, length = 0, 0, 1
        path[0] = 0
        if shared:
            atomic_add(visits, 0, 1)
        v = 0.0
        while True:
            if puct > 0:
                if prior[node, 0] < 0 or prior[node, 1] < 0 or prior[node, 2] < 0:   # unset, or another worker
                                                                                     # is still writing the row
                    if fovea is None:
                        p = nb_net_policy(weights, nb_net_input(b, hd, hg, al, me, crop))
                    else:
                        p = nb_fovea_prior(fovea, b, hd, hg, al, me)
                    prior[node] = p
                if shared:
                    a = nb_select_puct_shared(child, visits, value, prior, node, puct)
                else:
                    a = nb_select_puct(child, visits, value, prior, node, puct)
            else:
                a = nb_select(child, visits, value, node)
            nb_simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs,
                                   shift, hostile, hp, modelled, steer, steer_beta, turn + 1, steer_on)
            moves[me] = a
            turn = nb_step(b, hd, hg, al, death, turn, moves)
            if student is not None:
                n_filled = _record_heads(hd, al, b.shape[0], filled, n_filled)
            for i in range(R):
                pv[i] = 0 if moves[i] == 0 else 1
                nb_history_step(hs, i, moves[i])
            nxt = child[node, a]
            leaf_node = nxt < 0
            if not shared:
                if leaf_node and meta[NODES] < capacity:
                    nxt = meta[NODES]
                    meta[NODES] += 1
                    child[node, a] = nxt
            elif leaf_node:
                slot = atomic_add(meta, NODES, 1)
                if slot < capacity:
                    held = atomic_cas(flat, node * 3 + a, -1, slot)
                    nxt = slot if held == -1 else held          # another worker expanded it first: its node (the
                                                                # slot taken stays empty)
            if nxt >= 0:
                node = nxt
                path[length] = node
                length += 1
                if shared:
                    atomic_add(visits, node, 1)
            if not al[me]:
                v = nb_death_value(al, death, alive, me, turn, n0)
                break
            if int(al.sum()) == 1:
                v = 1.0
                break
            if leaf_node:
                ended = False
                for _ in range(rollout):
                    nb_simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv,
                                           ladder, hs, shift, hostile, hp, modelled, steer, steer_beta, turn + 1, steer_on)
                    moves[me] = nb_rollout_move(b, hd, hg, me, nb_uniform(rng))
                    turn = nb_step(b, hd, hg, al, death, turn, moves)
                    if student is not None:
                        n_filled = _record_heads(hd, al, b.shape[0], filled, n_filled)
                    for i in range(R):
                        pv[i] = 0 if moves[i] == 0 else 1
                        nb_history_step(hs, i, moves[i])
                    if not al[me]:
                        v = nb_death_value(al, death, alive, me, turn, n0)
                        ended = True
                        break
                    if int(al.sum()) == 1:
                        v = 1.0
                        ended = True
                        break
                if not ended:
                    if student is not None:
                        if n_filled < filled.shape[0]:
                            v = student_value(b, student[0], hd, hg, al, me, n0, student[1], student[2], student[3:],
                                              filled, n_filled)
                        else:                                   # more cells than recorded: the full scan
                            v = student_value(b, student[0], hd, hg, al, me, n0, student[1], student[2], student[3:])
                    elif value_net is not None:
                        v = learned_value(b, hd, al, me, n0, value_net)
                    elif leaf == LEAF_LIFE:
                        v = nb_life_value(b, hd, al, alive, me, n0)
                    else:
                        v = nb_leaf_value(b, hd, al, alive, me, n0)
                break
        if shared:
            for k in range(length):
                atomic_add(value, path[k], v)
        else:
            for k in range(length):
                visits[path[k]] += 1
                value[path[k]] += v
            meta[ITERATIONS] += 1
    if shared:
        atomic_add(meta, ITERATIONS, iterations)


@njit
def nb_reroot(tree, move):
    child, visits, value, meta, _, prior = tree
    n = meta[NODES]
    order = np.empty(n, np.int64)
    length = 0
    start = child[0, move]
    if start >= 0:
        order[0] = start
        length = 1
        k = 0
        while k < length:
            for a in range(3):
                c = child[order[k], a]
                if c >= 0:
                    order[length] = c
                    length += 1
            k += 1
    old_child = child[:n].copy()
    old_visits = visits[:n].copy()
    old_value = value[:n].copy()
    old_prior = prior[:n].copy()
    new_index = np.full(n, -1, np.int64)
    for i in range(length):
        new_index[order[i]] = i
    child[:n] = -1
    visits[:n] = 0
    value[:n] = 0.0
    prior[:n] = -1
    for i in range(length):
        old = order[i]
        visits[i] = old_visits[old]
        value[i] = old_value[old]
        prior[i] = old_prior[old]
        for a in range(3):
            if old_child[old, a] >= 0:
                child[i, a] = new_index[old_child[old, a]]
    meta[NODES] = max(1, length)
    meta[ITERATIONS] = 0


@njit
def nb_best_move(tree):
    child, visits, value = tree[0], tree[1], tree[2]
    best, best_visits, best_mean = 0, -1, -1.0
    for a in range(3):
        c = child[0, a]
        if c < 0:
            continue
        mean = value[c] / visits[c]
        if visits[c] > best_visits or (visits[c] == best_visits and mean > best_mean):
            best, best_visits, best_mean = a, visits[c], mean
    return best


_MASK = (1 << 64) - 1


def tree_seed(seed, p):
    return (seed + p * 0xD1B54A32D192ED03) & _MASK


def new_forest(trees, capacity, seed):
    child = np.full((trees, capacity, 3), -1, np.int32)
    visits = np.zeros((trees, capacity), np.int64)
    value = np.zeros((trees, capacity), np.float64)
    meta = np.zeros((trees, 2), np.int64)
    meta[:, 0] = 1
    rng = np.array([[tree_seed(seed, p)] for p in range(trees)], np.uint64)
    prior = np.full((trees, capacity, 3), -1, np.float32)
    return child, visits, value, meta, rng, prior


def clear_forest(forest, seed):
    """`forest` as new_forest(trees, capacity, seed) makes it, clearing only the nodes in use."""
    child, visits, value, meta, rng, prior = forest
    for p in range(child.shape[0]):
        n = int(meta[p, 0])
        prior[p, :n] = -1
        child[p, :n] = -1
        visits[p, :n] = 0
        value[p, :n] = 0.0
        meta[p] = (1, 0)
        rng[p, 0] = tree_seed(seed, p)


@njit
def nb_forest_search(forest, board, heads, heading, alive, me, iterations, leaf=LEAF_TERRITORY, hostile_k=0,
                     hostile_p=0.0, rollout=0):
    nb_forest_search_net(forest, board, heads, heading, alive, me, iterations, _no_weights(), 0, 0.0, 0, None, None,
                         None, None, None, None, leaf, hostile_k, hostile_p, rollout)


@njit(parallel=True, nogil=True)        # nogil: a Python thread (the student's context) runs during the search
def nb_forest_search_net(forest, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0,
                         value_net=None, straight=None, prev=None, ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY,
                         hostile_k=0, hostile_p=0.0, rollout=0, student=None, fovea=None, steer=None, steer_beta=1.0,
                         steer_on=None):
    child, visits, value, meta, rng, prior = forest
    for p in prange(child.shape[0]):
        nb_search_net((child[p], visits[p], value[p], meta[p], rng[p], prior[p]), board, heads, heading, alive,
                      me, iterations, weights, crop, puct, opponents, value_net, straight, prev, ladder, hist, shift,
                      leaf, hostile_k, hostile_p, rollout, student, fovea, False, steer, steer_beta, steer_on)


@njit(parallel=True, nogil=True)
def nb_shared_search_net(tree, rngs, board, heads, heading, alive, me, iterations, weights, crop, puct,
                         opponents=0, value_net=None, straight=None, prev=None, ladder=None, hist=None, shift=None,
                         leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0, rollout=0, student=None, fovea=None, steer=None,
                         steer_beta=1.0, steer_on=None):
    """One tree searched by rngs.shape[0] workers at once (21 Nov, Tiago: the depth of one tree with every core's
    iterations), each doing `iterations` (as each tree of nb_forest_search_net) with its own random stream. A node
    count past the capacity (slots claimed after it filled) is set back to it."""
    child, visits, value, meta, _, prior = tree
    for w in prange(rngs.shape[0]):
        nb_search_net((child, visits, value, meta, rngs[w], prior), board, heads, heading, alive, me, iterations,
                      weights, crop, puct, opponents, value_net, straight, prev, ladder, hist, shift, leaf, hostile_k,
                      hostile_p, rollout, student, fovea, True, steer, steer_beta, steer_on)
    if meta[NODES] > child.shape[0]:
        meta[NODES] = child.shape[0]


@njit
def nb_forest_reroot(forest, move):
    child, visits, value, meta, rng, prior = forest
    for p in range(child.shape[0]):
        nb_reroot((child[p], visits[p], value[p], meta[p], rng[p], prior[p]), move)


@njit
def nb_sync_roots(forest):
    child, visits, value = forest[0], forest[1], forest[2]
    trees = child.shape[0]
    for a in range(3):
        present = True
        n, w = 0, 0.0
        for p in range(trees):
            c = child[p, 0, a]
            if c < 0:
                present = False
                break
            n += visits[p, c]
            w += value[p, c]
        if not present or n == 0:
            continue
        share = n // trees
        for p in range(trees):
            c = child[p, 0, a]
            visits[p, c] = share
            value[p, c] = w / n * share
    for p in range(trees):
        total = 0
        for a in range(3):
            if child[p, 0, a] >= 0:
                total += visits[p, child[p, 0, a]]
        visits[p, 0] = total


@njit
def nb_forest_best_move(forest):
    child, visits, value = forest[0], forest[1], forest[2]
    best, best_visits, best_mean = 0, -1, -1.0
    for a in range(3):
        n, total = 0, 0.0
        for p in range(child.shape[0]):
            c = child[p, 0, a]
            if c >= 0:
                n += visits[p, c]
                total += value[p, c]
        if n == 0:
            continue
        mean = total / n
        if n > best_visits or (n == best_visits and mean > best_mean):
            best, best_visits, best_mean = a, n, mean
    return best


@njit
def _first_free(board, heads, heading, me):
    n = board.shape[0]
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return m
    return 0


@njit
def nb_endgame_move(board, heads, heading, alive, me):
    if nb_isolated(board, heads, alive, me):
        return nb_fill_move(board, heads, heading, me)
    return -1


@njit
def nb_policy(board, heads, heading, alive, me, u):
    if int(alive.sum()) < 2:
        return _first_free(board, heads, heading, me)
    end = nb_endgame_move(board, heads, heading, alive, me)
    if end >= 0:
        return end
    tree = _alloc(POLICY_ITERATIONS + 1, np.uint64(u * 9007199254740992.0))
    nb_search(tree, board, heads, heading, alive, me, POLICY_ITERATIONS)
    return nb_best_move(tree)


@njit
def nb_net_input(board, heads, heading, alive, i, crop):
    win = np.zeros((CHANNELS, crop, crop), np.uint8)
    nb_rider_window(board, heads, heading, alive, i, win)
    x = np.empty(CHANNELS * crop * crop + 1, np.float32)
    flat = win.ravel()
    for k in range(flat.shape[0]):
        x[k] = flat[k]
    x[-1] = alive.sum() / 17.0
    return x


@njit
def nb_net_forward(weights, x):
    w0, b0, w1, b1, wp, bp, wv, bv = weights
    h1 = np.maximum(_affine(x, w0, b0), np.float32(0))   # zero inputs skip their row: windows are mostly empty
    h2 = np.maximum(_affine(h1, w1, b1), np.float32(0))   # loops, not @: Numba's @ needs SciPy
    logits = _affine(h2, wp, bp)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return p, 1.0 / (1.0 + np.exp(-_affine(h2, wv, bv)[0]))


@njit
def nb_net_policy(weights, x):
    """nb_net_forward's move probabilities alone: what the search uses (priors, opponents' moves)."""
    w0, b0, w1, b1, wp, bp, wv, bv = weights
    h1 = np.maximum(_affine(x, w0, b0), np.float32(0))
    h2 = np.maximum(_affine(h1, w1, b1), np.float32(0))
    logits = _affine(h2, wp, bp)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return p


@njit
def _affine(x, w, b):
    """b + x @ w, row by row in input order (so the sums equal the readable twin's); an element loop, because
    `out += x[k] * w[k]` builds a temporary array for every row."""
    out = b.copy()
    m = out.shape[0]
    for k in range(x.shape[0]):
        xk = x[k]
        if xk != 0.0:
            for j in range(m):
                out[j] += xk * w[k, j]
    return out


FOVEA_WINDOW = 3 * 15 * 15 + 1       # the 15x15 window (nb_net_input's channels) and the alive count
FOVEA_HEADS = 8


@njit
def nb_fovea_prior(fovea, board, heads, heading, alive, me):
    """The foveated MLP's move probabilities at a node (agents.mcts.fovea_root's net): the window and the 8 nearest
    heads from the node, the exterior (4x4-block fullness beyond radius 7) counted on the node's board in the ROOT's
    frame (the net was trained with that offset). fovea = fovea_root.search_args(): the weights, each board cell's
    exterior block in the root's frame (-1: none), 1 / cells per block, the root's rounded exterior, and the first
    layer's sums at the root (bias + exterior); a node adds only the blocks that changed."""
    w0, b0, w1, b1, wp, bp, cellband, inv_count, coarse_root, h_root = fovea
    n = board.shape[0]
    nc = coarse_root.shape[0]
    h = h_root.copy()
    x = nb_net_input(board, heads, heading, alive, me, 15)
    for k in range(FOVEA_WINDOW):
        xk = x[k]
        if xk != 0.0:
            for j in range(h.shape[0]):
                h[j] += xk * w0[k, j]
    cnt = np.zeros(nc, np.float32)
    flat = board.ravel()
    for cell in range(n * n):
        if flat[cell] != 0:
            c = cellband[cell]
            if c >= 0:
                cnt[c] += 1
    for c in range(nc):
        d = np.float32(np.rint(cnt[c] * inv_count[c] * np.float32(255))) / np.float32(255) - coarse_root[c]
        if d != 0.0:
            row = FOVEA_WINDOW + c
            for j in range(h.shape[0]):
                h[j] += d * w0[row, j]
    r0, c0, h0 = heads[me, 0], heads[me, 1], heading[me]
    right = (h0 + 1) % 4
    R = alive.shape[0]
    dist = np.full(R, 1 << 30, np.int64)
    fo = np.zeros(R, np.int64)
    so = np.zeros(R, np.int64)
    for j in range(R):
        if alive[j] and j != me:
            dr = (heads[j, 0] - r0 + n // 2) % n - n // 2
            dc = (heads[j, 1] - c0 + n // 2) % n - n // 2
            fo[j] = dr * DR[h0] + dc * DC[h0]
            so[j] = dr * DR[right] + dc * DC[right]
            dist[j] = abs(fo[j]) + abs(so[j])
    order = np.argsort(dist, kind="mergesort")
    base = FOVEA_WINDOW + nc
    for slot in range(min(FOVEA_HEADS, R)):
        j = order[slot]
        if dist[j] >= 1 << 30:
            break
        row = base + 8 * slot
        rel = (heading[j] - h0) % 4
        for j2 in range(h.shape[0]):
            h[j2] += (np.float32(fo[j] / 64) * w0[row, j2] + np.float32(so[j] / 64) * w0[row + 1, j2]
                      + np.float32(dist[j] / 128) * w0[row + 2, j2] + w0[row + 3, j2] + w0[row + 4 + rel, j2])
    for j in range(h.shape[0]):
        if h[j] < 0:
            h[j] = 0
    h2 = np.maximum(_affine(h, w1, b1), np.float32(0))
    logits = _affine(h2, wp, bp)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return p


def merge_scratch(capacity):
    """The arrays nb_merge_forest works in: the last merged tree (the base each tree's gain is measured from; its node
    count base_n[0], 0 = none yet, as at a fresh move) and the merge being built."""
    return (np.full((capacity, 3), -1, np.int32), np.zeros(capacity, np.int64), np.zeros(capacity, np.float64),
            np.full((capacity, 3), -1, np.float32), np.zeros(1, np.int64),
            np.full((capacity, 3), -1, np.int32), np.zeros(capacity, np.int64), np.zeros(capacity, np.float64),
            np.full((capacity, 3), -1, np.float32))


@njit
def nb_merge_forest(forest, base_child, base_visits, base_value, base_prior, base_n, out_child, out_visits, out_value,
                    out_prior, scaled=False):
    """The forest's trees merged into one that every tree continues from (play.py, MCTS_MERGE): nodes matched by our
    moves from the root (the trees are open-loop over our moves), breadth first; a node's visits and value are the
    base's plus every tree's gain since the base (a tree holds the base as it was copied to it), its priors those of
    the tree that visited it most. Nodes past the capacity are dropped (their parent keeps their visits). scaled: each
    tree gets a 1/trees share of the merged node (its mean kept, at least one visit), so it explores as a tree of its
    own size over the shared statistics (21 Nov: with the whole merge every tree piles onto the same leader); the base
    keeps the whole. Returns the merged node count."""
    child, visits, value, meta, _, prior = forest
    trees, capacity = child.shape[0], child.shape[1]
    bound = 0
    for t in range(trees):
        bound += meta[t, NODES]
    bound = min(bound, capacity)
    qidx = np.full((bound, trees), -1, np.int64)
    qb = np.full(bound, -1, np.int64)
    for t in range(trees):
        qidx[0, t] = 0
    qb[0] = 0 if base_n[0] > 0 else -1
    n, head = 1, 0
    while head < n:
        o = head
        head += 1
        bi = qb[o]
        bv = base_visits[bi] if bi >= 0 else 0
        bw = base_value[bi] if bi >= 0 else 0.0
        v, w = bv, bw
        if bi >= 0 and scaled:                          # what the base gave each tree: its share
            bv_t = max(1, bv // trees) if bv > 0 else 0
            bw = bw * bv_t / bv if bv > 0 else 0.0
            bv = bv_t
        best_t, best_n = -1, -1
        for t in range(trees):
            i = qidx[o, t]
            if i < 0:
                continue
            v += visits[t, i] - bv if bi >= 0 else visits[t, i]
            w += value[t, i] - bw if bi >= 0 else value[t, i]
            if prior[t, i, 0] >= 0 and visits[t, i] > best_n:
                best_t, best_n = t, visits[t, i]
        out_visits[o] = v
        out_value[o] = w
        for a in range(3):
            if best_t >= 0:
                out_prior[o, a] = prior[best_t, qidx[o, best_t], a]
            elif bi >= 0:
                out_prior[o, a] = base_prior[bi, a]
            else:
                out_prior[o, a] = -1.0
        for a in range(3):
            out_child[o, a] = -1
            present = False
            for t in range(trees):
                i = qidx[o, t]
                if i >= 0 and child[t, i, a] >= 0:
                    present = True
                    break
            if not present or n >= bound:
                continue
            for t in range(trees):
                i = qidx[o, t]
                qidx[n, t] = child[t, i, a] if i >= 0 else -1
            qb[n] = base_child[bi, a] if bi >= 0 else -1
            out_child[o, a] = n
            n += 1
    for t in range(trees):
        old = meta[t, NODES]
        for k in range(n):
            for a in range(3):
                child[t, k, a] = out_child[k, a]
                prior[t, k, a] = out_prior[k, a]
            if scaled and out_visits[k] > 0:
                share = max(1, out_visits[k] // trees)
                visits[t, k] = share
                value[t, k] = out_value[k] * share / out_visits[k]
            else:
                visits[t, k] = out_visits[k]
                value[t, k] = out_value[k]
        for k in range(n, old):
            for a in range(3):
                child[t, k, a] = -1
                prior[t, k, a] = -1.0
            visits[t, k] = 0
            value[t, k] = 0.0
        meta[t, NODES] = n
    for k in range(n):
        for a in range(3):
            base_child[k, a] = out_child[k, a]
            base_prior[k, a] = out_prior[k, a]
        base_visits[k] = out_visits[k]
        base_value[k] = out_value[k]
    base_n[0] = n
    return n
