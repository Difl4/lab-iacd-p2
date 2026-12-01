"""Open-loop Monte-Carlo tree search over our own moves; the opponents are sampled, not searched.

A tree node is a sequence of our moves from the root, not a board: every iteration replays the root
position, and at each step our move comes from the tree while every opponent plays a random move that
does not enter a trail (the spec's suggested opponent model). The same node therefore stands for many
sampled futures, and its mean value averages over them.

An iteration walks down by UCB1, adds one node, and scores the position it reached:

* we died: our exact normalised rank among the riders alive at the root, as `rules.ranks` gives it;
* everyone else died: 1;
* otherwise `leaf_value`, a guess at the normalised rank from territory. This is the function a
  learned value replaces. With leaf=LEAF_LIFE (MCTS_LEAF=life), `life_value`: the same guess from each
  rider's expected lifetime, where a cell sealed off counts in full and a contested one about half.

Values are normalised ranks, (N - rank) / (N - 1) over the N riders alive at the root: 1 first, 0 last.

The tree is six arrays (`new_tree`), so a search can be continued call after call: play() runs it in
chunks between clock checks, and the chunks give the same tree as one call. Random numbers come from
a SplitMix64 stream kept in the tree, identical in both twins.
"""

import math
from pathlib import Path

import numpy as np

from submission.tron.encoding import DC, DR, TURN
from submission.tron.standard.features import rider_window, territory
from submission.tron.standard.fill import fill_move, isolated
from submission.tron.standard.rules import step

#: the tree's arrays, in order
CHILD, VISITS, VALUE, META, RNG, PRIOR = range(6)
#: entries of META
NODES, ITERATIONS = 0, 1

EXPLORE = 0.5            # UCB1 constant; values lie in [0, 1]
RANK_WEIGHT = 0.5        # leaf_value: rank guess against territory share
POLICY_ITERATIONS = 48   # policy() searches a fixed number of iterations; play() searches by the clock
NET_ARRAYS = ("w0", "b0", "w1", "b1", "wp", "bp", "wv", "bv")   # agents.mcts.train.train.export

_MASK = (1 << 64) - 1
_UNIT = 1.0 / 9007199254740992.0     # 2**-53


def new_tree(capacity, seed):
    """An empty tree with room for `capacity` nodes; node 0 is the root."""
    child = np.full((capacity, 3), -1, np.int32)
    visits = np.zeros(capacity, np.int64)
    value = np.zeros(capacity, np.float64)
    meta = np.array([1, 0], np.int64)
    rng = np.array([seed], np.uint64)
    prior = np.full((capacity, 3), -1, np.float32)   # the net's move probabilities at a node; -1: not asked
    return child, visits, value, meta, rng, prior


def uniform(rng):
    """The next number in [0, 1) of the SplitMix64 stream held in rng[0]."""
    s = (int(rng[0]) + 0x9E3779B97F4A7C15) & _MASK
    rng[0] = s
    z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    z ^= z >> 31
    return (z >> 11) * _UNIT


def opponent_moves(board, heads, heading, alive, me, rng, moves):
    """A random move that does not enter a trail for every living opponent (forward when none)."""
    n = board.shape[0]
    for i in range(len(alive)):
        moves[i] = 0
        if i == me or not alive[i]:
            continue
        free = 0
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                free += 1
        k = int(uniform(rng) * free)
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                if k == 0:
                    moves[i] = m
                    break
                k -= 1


def nearest_reachable(board, heads, alive, me, k):
    """The k living opponents fewest steps from our head through free cells, as a mask over the riders.
    An opponent walled off from us is never one: it cannot meet us in this position or in any below it."""
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    dist[heads[me, 0], heads[me, 1]] = 0
    queue, first = [(int(heads[me, 0]), int(heads[me, 1]))], 0
    while first < len(queue):
        r, c = queue[first]
        first += 1
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                queue.append((rr, cc))
    steps = {}
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        near = [int(dist[(heads[i, 0] + DR[d]) % n, (heads[i, 1] + DC[d]) % n]) for d in range(4)]
        if any(v >= 0 for v in near):
            steps[i] = min(v for v in near if v >= 0) + 1
    chosen = np.zeros(len(alive), np.bool_)
    chosen[sorted(steps, key=lambda i: (steps[i], i))[:k]] = True
    return chosen


def straight_table(p):
    """A constant P(straight): opponent_moves_net's table filled with p."""
    return np.full((2, 2, 5), float(p))


def read_table(path):
    """A table file's (2, 2, 5) P(straight): its "table" maps "previous move,free moves,wall bucket" to P."""
    import json
    table = np.zeros((2, 2, 5))
    for key, p in json.loads(Path(path).read_text())["table"].items():
        prev, nfree, bucket = (int(x) for x in key.split(","))
        table[prev, nfree - 2, bucket - 1] = p
    return table


def rider_tables(table, seen, strength):
    """opponent_moves_net's table with two rows per rider: `table` moved, for each rider and previous move, by
    what that rider was seen to do. seen[i, previous move] = (its decisions seen, the times it kept straight, the
    times `table` expected it to in those same situations); the gap between the last two, in log-odds and with
    `strength` pseudo-decisions on each side (half of them straight), shifts every cell of that row alike, so
    the table keeps its shape: a rider seen only on open road still turns at a wall."""
    base = np.clip(np.asarray(table, np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(base / (1 - base))
    n, s, e = seen[:, :, 0], seen[:, :, 1], seen[:, :, 2]
    c = strength / 2
    shift = np.log((s + c) / (n - s + c)) - np.log((e + c) / (n - e + c))
    out = 1 / (1 + np.exp(-(logit[None] + shift[:, :, None, None])))
    return np.ascontiguousarray(out.reshape(2 * len(seen), *base.shape[1:]))


def wall_ahead(board, r, c, h, cap=9):
    """Free cells from (r, c) straight on in heading h before a wall, at most cap."""
    n = board.shape[0]
    d = 0
    while d < cap and board[(r + DR[h] * (d + 1)) % n, (c + DC[h] * (d + 1)) % n] == 0:
        d += 1
    return d


def wall_bucket(d):
    """The table's last axis for d free cells ahead: 1, 2, 3-4, 5-8, 9 or more."""
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


# The history table (experiments/2026-11-13-opponent-history): a rider's move distribution by its legal moves, the
# walls around it and its own recent moves, in a frame mirrored so that its last turn was to the left. Axes:
# legal-move mask (bit m: move m free), wall ahead, wall to the frame's left, to its right, straights in a row,
# turned before, the turn before that one (none / same side / opposite side), this run against the run before the
# last turn, the move.
LADDER_SHAPE = (8, 6, 5, 5, 7, 2, 3, 7, 3)
#: columns of a rider's history row
RUN, SIDE1, SIDE2, PREV_RUN = range(4)


def read_ladder(path):
    """A history table file (agents/mcts/train/ladder.py): an .npz holding `table`, or an .npy, of LADDER_SHAPE."""
    path = str(path)
    loaded = np.load(path)
    table = np.ascontiguousarray(loaded["table"] if path.endswith(".npz") else loaded, np.float64)
    if table.shape != LADDER_SHAPE:
        raise ValueError(f"{path}: shape {table.shape}, not {LADDER_SHAPE}")
    return table


def new_history(riders):
    """Every rider before its first move: no run, never turned."""
    hist = np.zeros((riders, 4), np.int32)
    hist[:, PREV_RUN] = -1
    return hist


def history_step(hist, i, move):
    """Rider i's history after it plays `move` (0 straight, 1 left, 2 right)."""
    if move == 0:
        hist[i, RUN] += 1
    else:
        hist[i, PREV_RUN] = hist[i, RUN] if hist[i, SIDE1] else -1
        hist[i, RUN] = 0
        hist[i, SIDE2] = hist[i, SIDE1]
        hist[i, SIDE1] = move


def ladder_wall_bucket(d):
    """Free cells straight ahead: 0 (blocked), 1, 2, 3-4, 5-8, 9 or more."""
    return 0 if d == 0 else 1 if d == 1 else 2 if d == 2 else 3 if d <= 4 else 4 if d <= 8 else 5


def ladder_side_bucket(d):
    """Free cells to one side before a wall: 0-1, 2, 3-4, 5-8, 9 or more."""
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


def ladder_run_bucket(k):
    return 0 if k == 0 else 1 if k == 1 else 2 if k == 2 else 3 if k <= 4 else 4 if k <= 8 else 5 if k <= 16 else 6


def ladder_gap_bucket(run, previous_run):
    """This run against the one before the last turn (boxes and spirals turn when they match); 0: none before."""
    if previous_run < 0:
        return 0
    g = run - previous_run
    return 1 if g <= -3 else 2 if g == -2 else 3 if g == -1 else 4 if g == 0 else 5 if g == 1 else 6


def mirror_mask(mask):
    """The legal-move mask with left (bit 1) and right (bit 2) swapped."""
    return (mask & 1) | ((mask >> 2) & 1) << 1 | ((mask >> 1) & 1) << 2


def ladder_context(mask, wall, left, right, run, side1, side2, previous_run):
    """(mirrored, the table's index without the move axis) for a rider with this legal-move mask, `wall` free cells
    ahead, `left` and `right` free cells to its sides (at most 9 counted each) and history; mirrored: its last turn
    was right, so left and right swap."""
    mirrored = side1 == 2
    before = 0 if side2 == 0 else 1 if side2 == side1 else 2
    if mirrored:
        left, right = right, left
    return mirrored, (mirror_mask(mask) if mirrored else mask, ladder_wall_bucket(wall), ladder_side_bucket(left),
                      ladder_side_bucket(right), ladder_run_bucket(run), int(side1 != 0), before,
                      ladder_gap_bucket(run, previous_run))


def ladder_probs(board, heads, heading, i, hist, ladder):
    """(legal-move mask, mirrored, the table's three weights in its frame) for rider i; None when it has fewer than
    two free moves. The table's move j is the rider's move (0, 2, 1)[j] when mirrored, else j."""
    n = board.shape[0]
    mask = 0
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
            mask |= 1 << m
    if mask in (0, 1, 2, 4):
        return None
    wall = wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]) if mask & 1 else 0
    left = wall_ahead(board, heads[i, 0], heads[i, 1], (heading[i] + TURN[1]) % 4)
    right = wall_ahead(board, heads[i, 0], heads[i, 1], (heading[i] + TURN[2]) % 4)
    mirrored, ctx = ladder_context(mask, wall, left, right, hist[i, RUN], hist[i, SIDE1], hist[i, SIDE2],
                                   hist[i, PREV_RUN])
    return mask, mirrored, ladder[ctx]


def ladder_move(board, heads, heading, i, hist, ladder, u, shift=None):
    """Rider i's move drawn with the uniform number u from the history table, among its free moves; -1 when it
    has fewer than two (the caller's rule). shift[i]: what rider i is seen to do, as factors on the table's three
    moves in its frame (play.ladder_shift)."""
    found = ladder_probs(board, heads, heading, i, hist, ladder)
    if found is None:
        return -1
    mask, mirrored, p = found
    if shift is not None:
        p = p * shift[i]
    order = (0, 2, 1) if mirrored else (0, 1, 2)       # the table's move j is the rider's move order[j]
    total = 0.0
    for j in range(3):
        if mask >> order[j] & 1:
            total += float(p[j])
    x = u * total
    last = 0
    for j in range(3):
        if mask >> order[j] & 1:
            last = order[j]
            x -= float(p[j])
            if x < 0:
                return order[j]
    return last


STEER_EPS = 1e-4     # optimized.STEER_EPS


def steer_band(depth):
    """optimized.nb_steer_band."""
    return (0 if depth <= 1 else 1 if depth <= 5 else 2 if depth <= 10 else 3 if depth <= 20 else 4 if depth <= 40
            else 5 if depth <= 80 else -1)


def opponent_moves_net(board, heads, heading, alive, me, rng, moves, weights, crop, radius, chosen, straight=None, prev=None,
                       ladder=None, hist=None, shift=None, steer=None, steer_beta=1.0, depth=0, steer_on=None):
    """opponent_moves, except that an opponent that is `chosen`, or whose head is within `radius` cells of
    ours (torus, either axis), samples its move from the net's policy (net_input from its own view) among
    its free moves. The others, given a `straight` table, keep straight on with probability
    straight[its previous move (0 straight, 1 turned), its free moves - 2, wall_bucket(wall_ahead)] when
    they can and have a choice (the turns share the rest; experiments/2026-11-12-opponent-model); a table of
    two rows per rider (rider i's at 2 i and 2 i + 1) gives each opponent its own (rider_tables); without
    one they pick any free move alike. Given a `ladder` (LADDER_SHAPE) and every rider's `hist`ory, the others draw
    from it instead (ladder_move). One random number per opponent either way, so radius 0, nobody chosen and no
    table is opponent_moves exactly. steer: optimized.nb_opponent_moves_net's (forecasts of predictable riders)."""
    n = board.shape[0]
    band = steer_band(depth) if steer is not None else -1
    for i in range(len(alive)):
        moves[i] = 0
        if i == me or not alive[i]:
            continue
        free = [m for m in range(3)
                if board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                         (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]
        u = uniform(rng)
        dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
        dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
        if free and (chosen[i] or max(min(dr, n - dr), min(dc, n - dc)) <= radius):
            p = net_forward(weights, net_input(board, heads, heading, alive, i, crop))[0]
            total = sum(float(p[m]) for m in free)
            x = u * total
            moves[i] = free[-1]
            for m in free:
                x -= float(p[m])
                if x < 0:
                    moves[i] = m
                    break
        elif ladder is not None and len(free) > 1:
            moves[i] = ladder_move(board, heads, heading, i, hist, ladder, u, shift)
        elif steer is not None and band >= 0 and len(free) > 1 and (steer_on is None or steer_on[i, band]):
            k, p = len(free), -1.0
            if straight is not None and free[0] == 0:
                row = prev[i] + (2 * i if len(straight) > 2 else 0)
                p = straight[row, k - 2, wall_bucket(wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]))]
            w = []
            for j, m in enumerate(free):
                base = 1.0 / k if p < 0 else (p if j == 0 else (1.0 - p) / (k - 1))
                h = (heading[i] + TURN[m]) % 4
                q = float(steer[i, band, (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n])
                w.append(base * (STEER_EPS + q) ** steer_beta)
            x = u * sum(w)
            moves[i] = free[-1]
            for j, m in enumerate(free):
                x -= w[j]
                if x < 0:
                    moves[i] = m
                    break
        elif straight is not None and len(free) > 1 and free[0] == 0:
            row = prev[i] + (2 * i if len(straight) > 2 else 0)
            p = straight[row, len(free) - 2, wall_bucket(wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]))]
            moves[i] = 0 if u < p else free[1 + int((u - p) / (1.0 - p) * (len(free) - 1))]
        elif free:
            moves[i] = free[int(u * len(free))]


def torus_distance(n, r0, c0, r1, c1):
    """Steps between two cells on the n x n torus with no trails in the way (Manhattan, wrapped)."""
    dr, dc = abs(int(r0) - int(r1)), abs(int(c0) - int(c1))
    return min(dr, n - dr) + min(dc, n - dc)


def hostile_moves(board, heads, heading, alive, me, rng, moves, hostile, p):
    """With probability p, each living rider in the `hostile` mask drops its sampled move for the free move that
    brings its head closest to ours (torus_distance; ties to forward, then left, then right): an opponent that
    contests our space instead of minding its own (experiments/2026-11-17-kept-space). One random number per
    hostile rider still alive, whatever it plays, so the stream does not depend on the board."""
    n = board.shape[0]
    for i in range(len(alive)):
        if i == me or not alive[i] or not hostile[i]:
            continue
        if uniform(rng) >= p:
            continue
        best, best_d = -1, 0
        for m in range(3):
            h = (heading[i] + TURN[m]) % 4
            r, c = (heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n
            if board[r, c] == 0:
                d = torus_distance(n, r, c, heads[me, 0], heads[me, 1])
                if best < 0 or d < best_d:
                    best, best_d = m, d
        if best >= 0:
            moves[i] = best


def rollout_move(board, heads, heading, me, u):
    """Our move in a rollout: any free move whose cell is not a dead end (it has a free neighbour), alike; else any
    free move; else forward. Cheap on purpose: it only has to carry the line past the tree without suicide."""
    n = board.shape[0]
    safe, free = [], []
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        free.append(m)
        if any(board[(r + DR[d]) % n, (c + DC[d]) % n] == 0 for d in range(4)):
            safe.append(m)
    pool = safe or free
    return pool[int(u * len(pool))] if pool else 0


def simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs, shift,
                        hostile, hostile_p, modelled, steer=None, steer_beta=1.0, depth=0, steer_on=None):
    """Every opponent's move for one simulated step: opponent_moves_net when `modelled` (a net radius, a table),
    else opponent_moves; then the hostile ones (hostile_moves) when hostile_p > 0."""
    if modelled:
        opponent_moves_net(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs, shift,
                           steer, steer_beta, depth, steer_on)
    else:
        opponent_moves(b, hd, hg, al, me, rng, moves)
    if hostile_p > 0:
        hostile_moves(b, hd, hg, al, me, rng, moves, hostile, hostile_p)


def select(child, visits, value, node):
    """The first move never tried from `node`, else the move with the highest UCB1 score."""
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


def select_puct(child, visits, value, prior, node, puct):
    """PUCT (AlphaZero's selection): mean value plus a bonus led by the net's prior. A move never tried
    counts at its parent's mean value, so a move the net rules out may never be tried."""
    parent = visits[node]
    fpu = value[node] / parent if parent > 0 else 0.5
    root_n = math.sqrt(max(1, parent))
    best, best_score = 0, -math.inf
    for a in range(3):
        c = child[node, a]
        q, n = (fpu, 0) if c < 0 else (value[c] / visits[c], visits[c])
        score = q + puct * float(prior[node, a]) * root_n / (1 + n)
        if score > best_score:
            best, best_score = a, score
    return best


def death_value(alive, death, start_alive, me, turn, n0):
    """Our exact normalised rank when we died on `turn`: the survivors rank above, same-turn deaths tie."""
    better, tied = 0, 0
    for i in range(len(alive)):
        if not start_alive[i]:
            continue
        if alive[i]:
            better += 1
        elif death[i] == turn:
            tied += 1
    rank = better + (tied + 1) / 2
    return (n0 - rank) / (n0 - 1)


def leaf_value(board, heads, alive, start_alive, me, n0):
    """A guess at our normalised rank while alive: riders with more territory are taken to outlive us.

    Blended with our territory against the opponents' mean, so a move that gains cells counts even when
    it changes no comparison. Untuned: the weights are the first thing a learned value replaces.
    """
    counts = territory(board, heads, alive)
    mine = counts[me]
    better, others, total = 0.0, 0, 0.0
    for i in range(len(alive)):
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


#: leaf evaluations: LEAF_TERRITORY is leaf_value (the default), LEAF_LIFE is life_value
LEAF_TERRITORY, LEAF_LIFE = 0, 1

#: life_value's estimate of the turns a rider still in contact lives: LIFE_OWNED per cell it reaches first, plus
#: LIFE_BASE. A cell still contested is worth about half a sealed one. Chosen on the games in data/games by how
#: well it orders the riders (experiments/2026-11-10-life-leaf/rank_fit.py); a sealed-off rider's is exact instead.
LIFE_OWNED, LIFE_BASE = 0.5, 100.0


def front_territory(board, heads, alive):
    """Per rider: (owned, front, even). owned is territory(): the free cells it reaches strictly first.
    front counts the owned cells next to a free cell it does not own (someone else's, or a tie): the
    border it can still lose; the head counts as one of its cells there, since two sides of a head touch
    only through it. even counts the owned cells (r + c) even, for the colour bound.

    front == 0 means sealed off: nobody else reaches any cell it reaches (fill.isolated, from the board)."""
    n = board.shape[0]
    R = len(alive)
    dist = np.full(board.shape, -1, dtype=np.int32)
    owner = np.full(board.shape, -1, dtype=np.int32)    # rider index, -2 a tie, -1 not reached
    queue = []
    for i in range(R):
        if alive[i]:
            r, c = heads[i]
            dist[r, c] = 0
            owner[r, c] = i if owner[r, c] == -1 else -2
            queue.append((r, c))
    k = 0
    while k < len(queue):                               # breadth first, as territory()
        r, c = queue[k]
        k += 1
        for d in range(4):
            nr, nc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[nr, nc]:
                continue
            if dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                owner[nr, nc] = owner[r, c]
                queue.append((nr, nc))
            elif dist[nr, nc] == dist[r, c] + 1 and owner[nr, nc] != owner[r, c]:
                owner[nr, nc] = -2
    owned = np.zeros(R, np.int64)
    front = np.zeros(R, np.int64)
    even = np.zeros(R, np.int64)
    for r, c in queue:
        i = owner[r, c]
        if i < 0:
            continue                                    # ties belong to nobody
        if dist[r, c] > 0:                              # a head is trail: it borders, but is not owned
            owned[i] += 1
            even[i] += (r + c) % 2 == 0
        for d in range(4):
            nr, nc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[nr, nc] == 0 and owner[nr, nc] != i:
                front[i] += 1
                break
    return owned, front, even


def life(owned, front, even):
    """Turns a rider is expected to live from now. Sealed off (front 0): the colour bound of its region,
    which the fill reaches almost exactly (median 0.99 of it in the stored games). Still in contact: the line."""
    if front == 0:
        return float(min(owned, 2 * min(even, owned - even) + 1))
    return LIFE_OWNED * owned + LIFE_BASE


def life_value(board, heads, alive, start_alive, me, n0):
    """leaf_value with each rider's expected lifetime (life) in place of its territory.

    The tournament ranks by survival, and a cell we reach first but can still lose is worth less than a
    cell sealed off: this is what lets the search prefer closing a big region to contesting a bigger one."""
    owned, front, even = front_territory(board, heads, alive)
    mine = life(owned[me], front[me], even[me])
    better, others, total = 0.0, 0, 0.0
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        theirs = life(owned[i], front[i], even[i])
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


def search(tree, board, heads, heading, alive, me, iterations, leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0,
           rollout=0):
    """Run `iterations` more iterations on `tree` from the root position (the arguments, left unchanged)."""
    search_net(tree, board, heads, heading, alive, me, iterations, None, 0, 0.0, 0, None, None, leaf=leaf,
               hostile_k=hostile_k, hostile_p=hostile_p, rollout=rollout)


def search_net(tree, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0, straight=None, prev=None,
               ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0, rollout=0,
               steer=None, steer_beta=1.0, steer_on=None):
    """search, selecting by PUCT with the net's policy (load_net) as priors when puct > 0. A node's
    prior is the net on the first position the search walks through it in. opponents > 0: opponents
    within that many cells move by the net too (opponent_moves_net); opponents < 0: the -opponents
    nearest ones that can reach us at the root do (nearest_reachable), wherever the search takes us.
    straight: the other opponents' straight-on table (opponent_moves_net), prev their moves before the root
    (play.root_prev; unknown: straight), carried through the simulation. ladder: the history table instead, hist
    every rider's history at the root (new_history, history_step), carried through the simulation likewise;
    shift each rider's factors on the table (ladder_move). leaf picks the evaluation of a position the tree has
    not seen: leaf_value (LEAF_TERRITORY) or life_value (LEAF_LIFE).

    hostile_k > 0 and hostile_p > 0: the hostile_k opponents nearest to us at the root by free cells
    (nearest_reachable) close on our head with probability hostile_p at every simulated step (hostile_moves), after
    their model has drawn. rollout > 0: a line that leaves the tree alive plays up to that many more steps, ours by
    rollout_move and the opponents as in the tree, before the leaf is scored; a death on the way scores as one.
    Both off (the defaults) draw no random number more, so the search is the one before them exactly."""
    child, visits, value, meta, rng, prior = tree
    capacity = child.shape[0]
    R = len(alive)
    n0 = int(alive.sum())
    b, hd, hg = board.copy(), heads.copy(), heading.copy()
    al = alive.copy()
    death = np.full(R, -1, np.int32)
    moves = np.zeros(R, np.int32)
    path = np.zeros(capacity + 1, np.int64)
    chosen, radius = np.zeros(R, np.bool_), opponents
    if opponents < 0:
        chosen, radius = nearest_reachable(board, heads, alive, me, -opponents), -1
    root_prev = np.zeros(R, np.int32) if prev is None else np.asarray(prev, np.int32)
    pv = root_prev.copy()
    root_hist = new_history(R) if hist is None else np.asarray(hist, np.int32)
    hs = root_hist.copy()
    hostile = np.zeros(R, np.bool_)
    if hostile_k > 0 and hostile_p > 0:
        hostile = nearest_reachable(board, heads, alive, me, hostile_k)
    else:
        hostile_p = 0.0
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
        while True:
            if puct > 0:
                if prior[node, 0] < 0:
                    prior[node] = net_forward(weights, net_input(b, hd, hg, al, me, crop))[0]
                a = select_puct(child, visits, value, prior, node, puct)
            else:
                a = select(child, visits, value, node)
            simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv, ladder, hs,
                                shift, hostile, hostile_p, modelled, steer, steer_beta, turn + 1, steer_on)
            moves[me] = a
            turn = step(b, hd, hg, al, death, turn, moves)
            for i in range(R):
                pv[i] = 0 if moves[i] == 0 else 1
                history_step(hs, i, moves[i])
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
                v = death_value(al, death, alive, me, turn, n0)
                break
            if int(al.sum()) == 1:
                v = 1.0
                break
            if leaf_node:
                ended = False
                for _ in range(rollout):
                    simulated_opponents(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv,
                                        ladder, hs, shift, hostile, hostile_p, modelled, steer, steer_beta, turn + 1, steer_on)
                    moves[me] = rollout_move(b, hd, hg, me, uniform(rng))
                    turn = step(b, hd, hg, al, death, turn, moves)
                    for i in range(R):
                        pv[i] = 0 if moves[i] == 0 else 1
                        history_step(hs, i, moves[i])
                    if not al[me]:
                        v, ended = death_value(al, death, alive, me, turn, n0), True
                        break
                    if int(al.sum()) == 1:
                        v, ended = 1.0, True
                        break
                if not ended:
                    if leaf == LEAF_LIFE:
                        v = life_value(b, hd, al, alive, me, n0)
                    else:
                        v = leaf_value(b, hd, al, alive, me, n0)
                break
        for k in range(length):
            visits[path[k]] += 1
            value[path[k]] += v
        meta[ITERATIONS] += 1


def reroot(tree, move):
    """Keep only the subtree under `move`, compacted to node 0 in breadth-first order (PopOut's reuse).

    The kept statistics were gathered against sampled opponent moves; the real ones are known now, so
    they are a prior, not exact. A move never tried leaves a fresh root."""
    child, visits, value, meta, _, prior = tree
    n = int(meta[NODES])
    start = child[0, move]
    order = []
    if start >= 0:
        order = [int(start)]
        k = 0
        while k < len(order):
            for a in range(3):
                c = child[order[k], a]
                if c >= 0:
                    order.append(int(c))
            k += 1
    old_child, old_visits, old_value = child[:n].copy(), visits[:n].copy(), value[:n].copy()
    old_prior = prior[:n].copy()
    new_index = {old: i for i, old in enumerate(order)}
    child[:n] = -1
    visits[:n] = 0
    value[:n] = 0.0
    prior[:n] = -1
    for i, old in enumerate(order):
        visits[i] = old_visits[old]
        value[i] = old_value[old]
        prior[i] = old_prior[old]
        for a in range(3):
            if old_child[old, a] >= 0:
                child[i, a] = new_index[int(old_child[old, a])]
    meta[NODES] = max(1, len(order))
    meta[ITERATIONS] = 0


def best_move(tree):
    """The root's most visited move; equal visits go to the higher mean value, then to the earlier move."""
    child, visits, value = tree[:3]
    best, best_visits, best_mean = 0, -1, -1.0
    for a in range(3):
        c = child[0, a]
        if c < 0:
            continue
        mean = value[c] / visits[c]
        if visits[c] > best_visits or (visits[c] == best_visits and mean > best_mean):
            best, best_visits, best_mean = a, visits[c], mean
    return best


def tree_seed(seed, p):
    """Tree p's random stream in a forest seeded `seed`."""
    return (seed + p * 0xD1B54A32D192ED03) & _MASK


def new_forest(trees, capacity, seed):
    """`trees` independent trees, one per core (root parallelism): the tree arrays with a leading axis."""
    child = np.full((trees, capacity, 3), -1, np.int32)
    visits = np.zeros((trees, capacity), np.int64)
    value = np.zeros((trees, capacity), np.float64)
    meta = np.zeros((trees, 2), np.int64)
    meta[:, 0] = 1
    rng = np.array([[tree_seed(seed, p)] for p in range(trees)], np.uint64)
    prior = np.full((trees, capacity, 3), -1, np.float32)
    return child, visits, value, meta, rng, prior


def forest_tree(forest, p):
    return tuple(a[p] for a in forest)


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


def forest_search(forest, board, heads, heading, alive, me, iterations, leaf=LEAF_TERRITORY, hostile_k=0,
                  hostile_p=0.0, rollout=0):
    """`iterations` more in every tree; the trees share nothing, so the order does not matter."""
    forest_search_net(forest, board, heads, heading, alive, me, iterations, None, 0, 0.0, 0, None, None, leaf=leaf,
                      hostile_k=hostile_k, hostile_p=hostile_p, rollout=rollout)


def forest_search_net(forest, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents=0,
                      straight=None, prev=None, ladder=None, hist=None, shift=None, leaf=LEAF_TERRITORY, hostile_k=0,
                      hostile_p=0.0, rollout=0, steer=None, steer_beta=1.0, steer_on=None):
    for p in range(forest[0].shape[0]):
        search_net(forest_tree(forest, p), board, heads, heading, alive, me, iterations, weights, crop, puct,
                   opponents, straight, prev, ladder, hist, shift, leaf, hostile_k, hostile_p, rollout, steer, steer_beta,
                   steer_on)


def forest_reroot(forest, move):
    for p in range(forest[0].shape[0]):
        reroot(forest_tree(forest, p), move)


def sync_roots(forest):
    """Checkpoint sync: every tree's root children take the forest's mean visits, and the value that
    keeps the pooled mean, per move present in every tree. The subtrees stay each tree's own."""
    child, visits, value = forest[:3]
    trees = child.shape[0]
    for a in range(3):
        present = True
        n, w = 0, 0.0
        for p in range(trees):
            c = child[p, 0, a]
            if c < 0:
                present = False
                break
            n += int(visits[p, c])
            w += float(value[p, c])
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
                total += int(visits[p, child[p, 0, a]])
        visits[p, 0] = total


def forest_best_move(forest):
    """best_move on the root visits and values summed over the trees."""
    child, visits, value = forest[:3]
    best, best_visits, best_mean = 0, -1, -1.0
    for a in range(3):
        n, total = 0, 0.0
        for p in range(child.shape[0]):
            c = child[p, 0, a]
            if c >= 0:
                n += int(visits[p, c])
                total += float(value[p, c])
        if n == 0:
            continue
        mean = total / n
        if n > best_visits or (n == best_visits and mean > best_mean):
            best, best_visits, best_mean = a, n, mean
    return best


def endgame_move(board, heads, heading, alive, me):
    """The fill move once nobody can reach our region (tron.standard.fill), else -1: search."""
    if isolated(board, heads, alive, me):
        return fill_move(board, heads, heading, me)
    return -1


def policy(board, heads, heading, alive, me, u):
    if int(alive.sum()) < 2:
        return _first_free(board, heads, heading, me)
    end = endgame_move(board, heads, heading, alive, me)
    if end >= 0:
        return end
    tree = new_tree(POLICY_ITERATIONS + 1, int(u * 9007199254740992.0))
    search(tree, board, heads, heading, alive, me, POLICY_ITERATIONS)
    return best_move(tree)


def _first_free(board, heads, heading, me):
    n = board.shape[0]
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return m
    return 0


def load_net(path):
    """(crop, weights) from a file written by agents.mcts.train.train.export."""
    with np.load(path) as d:
        return int(d["crop"]), tuple(np.ascontiguousarray(d[k], np.float32) for k in NET_ARRAYS)


def net_input(board, heads, heading, alive, i, crop):
    """Rider i's network input: its window (tron.standard.features.rider_window), then riders alive / 17."""
    w = rider_window(board, heads, heading, alive, i, crop).ravel().astype(np.float32)
    return np.concatenate([w, np.array([alive.sum() / 17.0], np.float32)])


def net_forward(weights, x):
    """Move probabilities (forward, left, right) and the value in [0, 1]: two ReLU layers, two heads."""
    w0, b0, w1, b1, wp, bp, wv, bv = weights
    z = np.maximum(0, x @ w0 + b0)
    z = np.maximum(0, z @ w1 + b1)
    logits = z @ wp + bp
    p = np.exp(logits - logits.max())
    return p / p.sum(), float(1 / (1 + np.exp(-(z @ wv + bv)[0])))
