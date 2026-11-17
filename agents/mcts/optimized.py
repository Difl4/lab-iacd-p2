"""Numba twin of agents/mcts/standard.py: the same tree, the same random stream, the same moves."""

import math

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit, prange
from tron.optimized.features import CHANNELS, _neighbour, nb_rider_window, nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step
from agents.mcts.value import learned_value

from agents.mcts.standard import LEAF_LIFE, LEAF_TERRITORY, LIFE_BASE, LIFE_OWNED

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


@njit
def nb_opponent_moves_net(board, heads, heading, alive, me, rng, moves, weights, crop, radius, chosen, straight=None, prev=None,
                          ladder=None, hist=None, shift=None):
    n = board.shape[0]
    free = np.empty(3, np.int64)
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
                           hostile, hostile_p, modelled):
    """standard.simulated_opponents."""
    if modelled:
        nb_opponent_moves_net(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs,
                              shift)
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


@njit
def nb_search_net(tree, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0, value_net=None,
                  straight=None, prev=None, ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY, hostile_k=0,
                  hostile_p=0.0, rollout=0):
    """value_net (agents.mcts.value.load_value): leaves scored by the learned value instead of nb_leaf_value.
    Without one, leaf picks it as in standard.search_net: nb_leaf_value (LEAF_TERRITORY) or nb_life_value (LEAF_LIFE).
    hostile_k, hostile_p and rollout as in standard.search_net."""
    child, visits, value, meta, rng, prior = tree
    capacity = child.shape[0]
    R = alive.shape[0]
    n0 = int(alive.sum())
    b, hd, hg = board.copy(), heads.copy(), heading.copy()
    al = alive.copy()
    death = np.full(R, -1, np.int32)
    moves = np.zeros(R, np.int32)
    path = np.zeros(capacity + 1, np.int64)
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
    for _ in range(iterations):
        b[:] = board
        hd[:] = heads
        hg[:] = heading
        al[:] = alive
        death[:] = -1
        pv[:] = root_prev
        hs[:] = root_hist
        turn, node, length = 0, 0, 1
        path[0] = 0
        v = 0.0
        while True:
            if puct > 0:
                if prior[node, 0] < 0:
                    p = nb_net_policy(weights, nb_net_input(b, hd, hg, al, me, crop))
                    prior[node] = p
                a = nb_select_puct(child, visits, value, prior, node, puct)
            else:
                a = nb_select(child, visits, value, node)
            nb_simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs,
                                   shift, hostile, hp, modelled)
            moves[me] = a
            turn = nb_step(b, hd, hg, al, death, turn, moves)
            for i in range(R):
                pv[i] = 0 if moves[i] == 0 else 1
                nb_history_step(hs, i, moves[i])
            nxt = child[node, a]
            leaf_node = nxt < 0
            if leaf_node and meta[NODES] < capacity:
                nxt = meta[NODES]
                meta[NODES] += 1
                child[node, a] = nxt
            if nxt >= 0:
                node = nxt
                path[length] = node
                length += 1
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
                                           ladder, hs, shift, hostile, hp, modelled)
                    moves[me] = nb_rollout_move(b, hd, hg, me, nb_uniform(rng))
                    turn = nb_step(b, hd, hg, al, death, turn, moves)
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
                    if value_net is not None:
                        v = learned_value(b, hd, al, me, n0, value_net)
                    elif leaf == LEAF_LIFE:
                        v = nb_life_value(b, hd, al, alive, me, n0)
                    else:
                        v = nb_leaf_value(b, hd, al, alive, me, n0)
                break
        for k in range(length):
            visits[path[k]] += 1
            value[path[k]] += v
        meta[ITERATIONS] += 1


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


@njit(parallel=True)
def nb_forest_search_net(forest, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0,
                         value_net=None, straight=None, prev=None, ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY,
                         hostile_k=0, hostile_p=0.0, rollout=0):
    child, visits, value, meta, rng, prior = forest
    for p in prange(child.shape[0]):
        nb_search_net((child[p], visits[p], value[p], meta[p], rng[p], prior[p]), board, heads, heading, alive,
                      me, iterations, weights, crop, puct, opponents, value_net, straight, prev, ladder, hist, shift,
                      leaf, hostile_k, hostile_p, rollout)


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
