"""A learned leaf value: today's territory score (calibrated) plus a small net's correction, from facts the search
can measure at a leaf, so it scores a position by more than who reaches which cells first.

The facts (value_features): the territory pass's numbers ("basic", BASIC) and, with PLUGS, our territory's edges and
our one-cell plugs, measured on the full-resolution board: no judgement of what is a threat, the net weighs them.
Trained and chosen in experiments/2026-11-10-leaf-value (its dataset.py computes the same facts with these
functions); a weights file (export_value.py there) holds the standardisation, the MLP and the calibration.

The net predicts our final place among the riders alive at the leaf; learned_value puts it on the search's scale (the
riders alive at the root), where the riders that died since the root rank below us.
"""

import numpy as np

from submission.tron.optimized._jit import njit
from submission.tron.optimized.features import nb_neighbour
from submission.tron.encoding import DC, DR, TURN
from submission.tron.optimized.fill import nb_region, nb_usable

BASIC = 12               # the territory pass's numbers
PLUGS = 22               # + our territory's edges (5) and our one-cell plugs (5)
RIDERS = 17              # "alive" is the riders alive / 17, as trained
RANK_WEIGHT = 0.5        # agents.mcts.optimized.RANK_WEIGHT: leaf_value is the score this corrects (tested equal)
LOCAL_RADIUS = 30        # plug_facts_local's reach, in steps from the head


@njit
def owners(board, heads, alive):
    """Each free cell's owner, as nb_territory counts them: the rider reaching it strictly first, -2 a tie, -1
    nobody (walls, heads, cut-off cells); and each cell's distance from the nearest head (-1 unreached)."""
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
            nr, nc = nb_neighbour(r, c, k, n)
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
    for i in range(R):
        if alive[i]:
            owner[heads[i, 0], heads[i, 1]] = -1
    return owner, dist


@njit
def region_facts(board, owner, dist, me, riders, heads):
    """Rider `me`'s territory T (the cells it reaches strictly first) against the others':
    frontier   cells of T next to a free cell outside T
    opening    free cells outside T next to T
    bordering  opponents owning opening cells, and the most opening cells one opponent owns
    near20     cells of T within 20 steps
    Counts are raw (fit.py standardises). T is connected to the head (each cell's first reacher came through a
    cell of its own), so a fill over T from the head finds every cell of it."""
    n = board.shape[0]
    mark = np.zeros((n, n), np.int8)             # 1: a cell of T reached, 2: an opening cell counted
    per = np.zeros(riders, np.int64)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    tail = 0
    for k in range(4):
        r, c = nb_neighbour(heads[me, 0], heads[me, 1], k, n)
        if dist[r, c] >= 1 and owner[r, c] == me and mark[r, c] == 0:
            mark[r, c] = 1
            qr[tail], qc[tail] = r, c
            tail += 1
    frontier, n_open, near20 = 0, 0, 0
    head = 0
    while head < tail:
        r, c = qr[head], qc[head]
        head += 1
        if dist[r, c] <= 20:
            near20 += 1
        edge = False
        for k in range(4):
            nr, nc = nb_neighbour(r, c, k, n)
            if board[nr, nc] != 0:
                continue
            o = owner[nr, nc] if dist[nr, nc] >= 1 else -1      # owner is set only where the fill reached
            if o == me:
                if mark[nr, nc] == 0:
                    mark[nr, nc] = 1
                    qr[tail], qc[tail] = nr, nc
                    tail += 1
                continue
            edge = True
            if mark[nr, nc] == 0:
                mark[nr, nc] = 2
                n_open += 1
                if o >= 0:
                    per[o] += 1
        if edge:
            frontier += 1
    bordering = 0
    for i in range(riders):
        if per[i] > 0:
            bordering += 1
    return frontier, n_open, bordering, per.max(), near20


@njit
def _steps(board, heads, alive, me, mine, tr, tc):
    """Steps to cell (tr, tc) from rider `me`'s head (mine) or from the nearest other living head (not mine), -1 if
    unreachable: a flood fill that stops when it gets there."""
    n = board.shape[0]
    d = np.empty((n, n), np.int16)              # -2 a wall, -1 not reached yet (as nb_territory)
    for r in range(n):
        for c in range(n):
            d[r, c] = -2 if board[r, c] else -1
    qr = np.empty(n * n + alive.shape[0], np.int16)
    qc = np.empty(n * n + alive.shape[0], np.int16)
    tail = 0
    for i in range(alive.shape[0]):
        if alive[i] and (i == me) == mine:
            d[heads[i, 0], heads[i, 1]] = 0
            qr[tail], qc[tail] = heads[i, 0], heads[i, 1]
            tail += 1
    head = 0
    while head < tail:
        r, c = np.int64(qr[head]), np.int64(qc[head])
        head += 1
        for k in range(4):
            nr, nc = nb_neighbour(r, c, k, n)
            if d[nr, nc] == -1:
                d[nr, nc] = d[r, c] + 1
                if nr == tr and nc == tc:
                    return d[nr, nc]
                qr[tail], qc[tail] = nr, nc
                tail += 1
    return -1


@njit
def plug_facts(board, heads, alive, me):
    """One-cell plugs of rider `me`'s space: free cells whose filling cuts part of the region it can reach off from
    its head (articulation points, Tarjan's depth-first search from the head).
    region         free cells reachable from the head
    plug_kept/lost the cells kept / cut off by the single plug that cuts off the most
    plug_dist      our steps to that plug; plug_margin: the nearest opponent's steps there minus ours (the board
                   size if no plug or no opponent reaches it); small or negative = an opponent can get there first
    Counts are raw."""
    n = board.shape[0]
    r0, c0 = heads[me, 0], heads[me, 1]
    disc = np.empty((n, n), np.int16)           # -2 a wall, -1 not found yet, else when the search found it
    for r in range(n):
        for c in range(n):
            disc[r, c] = -2 if board[r, c] else -1
    # Per reached cell, indexed by its disc number: only the board-sized disc is initialised.
    low = np.empty(n * n + 1, np.int32)
    size = np.empty(n * n + 1, np.int32)
    cut = np.empty(n * n + 1, np.int32)
    cr = np.empty(n * n + 1, np.int16)
    cc = np.empty(n * n + 1, np.int16)
    su = np.empty(n * n + 1, np.int16)
    it = np.empty(n * n + 1, np.int8)
    t = 0
    disc[r0, c0] = 0
    cr[0], cc[0], low[0], size[0], cut[0] = r0, c0, 0, 1, 0
    su[0], it[0] = 0, 0
    top = 0
    while top >= 0:
        u = su[top]
        if it[top] < 4:
            k = it[top]
            it[top] += 1
            nr, nc = nb_neighbour(np.int64(cr[u]), np.int64(cc[u]), k, n)
            if nr == r0 and nc == c0:                          # the head joins all its neighbours
                low[u] = 0
                continue
            v = disc[nr, nc]
            if v == -2:
                continue
            if v == -1:
                t += 1
                disc[nr, nc] = t
                cr[t], cc[t], low[t], size[t], cut[t] = nr, nc, t, 1, 0
                top += 1
                su[top], it[top] = t, 0
            elif v < low[u]:
                low[u] = v
        else:
            top -= 1
            if top >= 0:
                p = su[top]
                if low[u] < low[p]:
                    low[p] = low[u]
                size[p] += size[u]
                if top > 0 and low[u] >= p:                    # p is not the head: plugging it cuts u's subtree off
                    cut[p] += size[u]
    region = size[0] - 1
    if region <= 0:
        return 0, 0, 0, 0, n
    best, key = 0, n * n
    for u in range(1, t + 1):                    # the first plug, row by row, among those cutting off the most
        cell = np.int64(cr[u]) * n + np.int64(cc[u])
        if cut[u] > best or (cut[u] == best and best > 0 and cell < key):
            best, key = cut[u], cell
    br, bc = key // n, key % n
    if best == 0:
        return region, region, 0, 0, n
    mine = _steps(board, heads, alive, me, True, br, bc)
    theirs = _steps(board, heads, alive, me, False, br, bc)
    return region, region - best, best, mine, (theirs - mine if theirs >= 0 else n)

@njit
def plug_facts_local(board, heads, alive, me, radius):
    """plug_facts within `radius` steps of rider `me`'s head: the same five facts, measured on the free cells it
    reaches in at most `radius` steps (region = how many), a plug's cut counting only those cells. Far cheaper early
    in the game, when the whole region is most of the board; a different fact, so its net is trained on it."""
    n = board.shape[0]
    r0, c0 = heads[me, 0], heads[me, 1]
    mine = np.empty((n, n), np.int16)           # -2 a wall, -1 not reached (or out of reach), else steps from the head
    for r in range(n):
        for c in range(n):
            mine[r, c] = -2 if board[r, c] else -1
    qr = np.empty(n * n, np.int16)
    qc = np.empty(n * n, np.int16)
    mine[r0, c0] = 0
    qr[0], qc[0] = r0, c0
    head, tail = 0, 1
    while head < tail:
        r, c = np.int64(qr[head]), np.int64(qc[head])
        head += 1
        if mine[r, c] >= radius:
            continue
        for k in range(4):
            nr, nc = nb_neighbour(r, c, k, n)
            if mine[nr, nc] == -1:
                mine[nr, nc] = mine[r, c] + 1
                qr[tail], qc[tail] = nr, nc
                tail += 1
    region = tail - 1
    if region <= 0:
        return 0, 0, 0, 0, n
    # Tarjan on the reached cells only (as plug_facts), indexed by discovery
    disc = np.full((n, n), -1, np.int16)
    low = np.empty(tail + 1, np.int32)
    size = np.empty(tail + 1, np.int32)
    cut = np.empty(tail + 1, np.int32)
    cr = np.empty(tail + 1, np.int16)
    cc = np.empty(tail + 1, np.int16)
    su = np.empty(tail + 1, np.int16)
    it = np.empty(tail + 1, np.int8)
    t = 0
    disc[r0, c0] = 0
    cr[0], cc[0], low[0], size[0], cut[0] = r0, c0, 0, 1, 0
    su[0], it[0] = 0, 0
    top = 0
    while top >= 0:
        u = su[top]
        if it[top] < 4:
            k = it[top]
            it[top] += 1
            nr, nc = nb_neighbour(np.int64(cr[u]), np.int64(cc[u]), k, n)
            if nr == r0 and nc == c0:                          # the head joins all its neighbours
                low[u] = 0
                continue
            if mine[nr, nc] < 0:                               # a wall, or out of reach
                continue
            v = disc[nr, nc]
            if v == -1:
                t += 1
                disc[nr, nc] = t
                cr[t], cc[t], low[t], size[t], cut[t] = nr, nc, t, 1, 0
                top += 1
                su[top], it[top] = t, 0
            elif v < low[u]:
                low[u] = v
        else:
            top -= 1
            if top >= 0:
                p = su[top]
                if low[u] < low[p]:
                    low[p] = low[u]
                size[p] += size[u]
                if top > 0 and low[u] >= p:
                    cut[p] += size[u]
    best, key = 0, n * n
    for u in range(1, t + 1):
        cell = np.int64(cr[u]) * n + np.int64(cc[u])
        if cut[u] > best or (cut[u] == best and best > 0 and cell < key):
            best, key = cut[u], cell
    if best == 0:
        return region, region, 0, 0, n
    br, bc = key // n, key % n
    theirs = _steps(board, heads, alive, me, False, br, bc)
    steps = np.int64(mine[br, bc])
    return region, region - best, best, steps, (theirs - steps if theirs >= 0 else n)


@njit
def fill(board, heads, alive):
    """One multi-source flood fill for every fact the leaf needs: each free cell's owner and distance (as owners),
    each rider's territory (as nb_territory, with its small types and counting) and whether its wave ever meets
    another rider's (touched): a rider whose wave meets nobody's is alone in its region (as nb_isolated); and the walls
    (filled cells) counted on the way."""
    n = board.shape[0]
    R = alive.shape[0]
    dist = np.empty((n, n), np.int16)           # -2 a wall, -1 not reached yet: one read per neighbour
    walls = 0
    for r in range(n):
        for c in range(n):
            if board[r, c]:
                dist[r, c] = -2
                walls += 1
            else:
                dist[r, c] = -1
    owner = np.empty((n, n), np.int8)            # valid where dist >= 1 (region_facts checks)
    touched = np.zeros(R, np.bool_)
    qr = np.empty(n * n + R, np.int16)
    qc = np.empty(n * n + R, np.int16)
    counts = np.zeros(R, np.int32)
    tail = 0
    for i in range(R):
        if alive[i]:
            r, c = heads[i, 0], heads[i, 1]
            if dist[r, c] != 0:
                dist[r, c] = 0
                owner[r, c] = i
            else:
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
            nr, nc = nb_neighbour(r, c, k, n)
            x = dist[nr, nc]
            if x == -2 or x == 0:                      # a wall or a head (a head is a wall on the board)
                continue
            if x == -1:
                dist[nr, nc] = d
                owner[nr, nc] = o
                if o >= 0:
                    counts[o] += 1
                qr[tail] = nr
                qc[tail] = nc
                tail += 1
            elif owner[nr, nc] != o:                   # two waves meet
                if o >= 0:
                    touched[o] = True
                if owner[nr, nc] >= 0:
                    touched[owner[nr, nc]] = True
                if x == d:
                    if owner[nr, nc] >= 0:
                        counts[owner[nr, nc]] -= 1
                    owner[nr, nc] = -2
    for i in range(R):
        if alive[i]:
            owner[heads[i, 0], heads[i, 1]] = -1
    return counts, owner, dist, touched, walls


@njit
def value_features(board, heads, alive, me, count, radius=0):
    """The first `count` facts (BASIC or PLUGS) of rider `me`, in the order the nets were trained on; with radius > 0
    the plug facts are plug_facts_local's."""
    n = board.shape[0]
    R = alive.shape[0]
    out = np.zeros(count, np.float64)
    a = 0
    for i in range(R):
        if alive[i]:
            a += 1
    counts, owner, dist, touched, filled = fill(board, heads, alive)
    free = max(1, n * n - filled)
    mine = counts[me]
    better, total, top, others = 0.0, 0.0, 0, 0
    near7, nearest = 0, n
    for i in range(R):
        if i == me or not alive[i]:
            continue
        others += 1
        total += counts[i]
        top = max(top, counts[i])
        if counts[i] > mine:
            better += 1.0
        elif counts[i] == mine:
            better += 0.5
        dr = abs(heads[i, 0] - heads[me, 0])
        dc = abs(heads[i, 1] - heads[me, 1])
        dr = min(dr, n - dr)
        dc = min(dc, n - dc)
        if max(dr, dc) <= 7:
            near7 += 1
        nearest = min(nearest, dr + dc)
    mean = total / others if others > 0 else 0.0
    share = 0.5 if mine + mean == 0 else mine / (mine + mean)
    rank_value = (a - 1 - better) / max(1, a - 1)
    iso = not touched[me]
    usable = nb_usable(board, heads[me, 0], heads[me, 1]) if iso else 0
    out[0] = RANK_WEIGHT * rank_value + (1 - RANK_WEIGHT) * share
    out[1] = rank_value
    out[2] = share
    out[3] = mine / free
    out[4] = top / free
    out[5] = mean / free
    out[6] = a / RIDERS
    out[7] = 1 - free / (n * n)
    out[8] = 1.0 if iso else 0.0
    out[9] = usable / free
    out[10] = near7 / 16
    out[11] = nearest / n
    if count > BASIC:
        f = region_facts(board, owner, dist, me, R, heads)
        p = plug_facts(board, heads, alive, me) if radius == 0 else plug_facts_local(board, heads, alive, me, radius)
        for k in range(5):
            out[BASIC + k] = f[k]
            out[BASIC + 5 + k] = p[k]
    return out


@njit
def value_forward(weights, x):
    """The net's predicted place among the riders alive (0..1): calibrated territory + the MLP's correction."""
    mu, sd, w1, b1, w2, b2, w3, b3, cal = weights
    h = ((x - mu) / sd).astype(np.float32)
    h1 = _dense_relu(h, w1, b1)
    h2 = _dense_relu(h1, w2, b2)
    out = b3[0]
    for j in range(h2.shape[0]):
        out += h2[j] * w3[j, 0]
    base = min(1.0, max(0.0, cal[0] * x[0] + cal[1]))
    return min(1.0, max(0.0, base + float(out)))


@njit
def _dense_relu(x, w, b):
    """relu(x @ w + b) as loops (numba's @ needs SciPy's BLAS, which the tournament may not have)."""
    out = b.copy()
    for i in range(x.shape[0]):
        if x[i] != 0:
            for j in range(w.shape[1]):
                out[j] += x[i] * w[i, j]
    for j in range(out.shape[0]):
        if out[j] < 0:
            out[j] = 0
    return out


@njit
def learned_value(board, heads, alive, me, n0, weights):
    """The leaf's value on the search's scale: our place among the n0 riders alive at the root (those that died
    since rank below us), from the net's place among the riders alive now."""
    count = weights[0].shape[0]
    v = value_forward(weights, value_features(board, heads, alive, me, count, int(weights[8][2])))
    a = 0
    for i in range(alive.shape[0]):
        if alive[i]:
            a += 1
    better = (1.0 - v) * (a - 1)
    return (n0 - 1 - better) / (n0 - 1)


def load_value(path):
    """The weights tuple value_forward takes, from an export_value.py file; its last entry, cal, holds the
    calibration (a, b) and the plug radius (0: the whole region)."""
    with np.load(path) as d:
        out = [np.ascontiguousarray(d[k], np.float64 if k in ("mu", "sd") else np.float32)
               for k in ("mu", "sd", "w1", "b1", "w2", "b2", "w3", "b3")]
        radius = float(d["radius"]) if "radius" in d.files else 0.0
        out.append(np.array([*np.asarray(d["cal"], np.float64)[:2], radius], np.float64))
    return tuple(out)


def no_value():
    """Weights of the right types, to compile the search with a learned value before one is loaded."""
    f32, f64 = np.float32, np.float64
    return (np.zeros(BASIC, f64), np.ones(BASIC, f64), np.zeros((BASIC, 1), f32), np.zeros(1, f32),
            np.zeros((1, 1), f32), np.zeros(1, f32), np.zeros((1, 1), f32), np.zeros(1, f32), np.zeros(3, f64))


@njit
def root_cut_priors(board, heads, heading, alive, me, prior, ratio, factor):
    """The root's priors with every move that cuts our space lowered: a move cuts when the cells we can still reach
    after it are fewer than `ratio` of the best move's; its prior is multiplied by `factor`, then all renormalised
    (experiments/2026-11-10-root-veto). The search can still choose a cutting move."""
    n = board.shape[0]
    b = board.copy()
    cells = np.full(3, -1, np.int64)
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if b[r, c] == 0:
            b[r, c] = 1
            cells[m] = nb_region(b, r, c).sum()
            b[r, c] = 0
    top = cells.max()
    out = prior.astype(np.float64)
    for m in range(3):
        if cells[m] >= 0 and cells[m] < ratio * top:
            out[m] *= factor
    total = out.sum()
    return (out / total).astype(np.float32) if total > 0 else prior.astype(np.float32)
