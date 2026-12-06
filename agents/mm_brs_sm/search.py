"""agents/mm_brs_fast with simultaneous moves: a matrix of our moves against the opponents' replies at every node.

Every other minimax of ours lets the opponents choose after seeing our move. In Tron everyone moves at once, so near
an opponent a paranoid search believes every contested cell is lost (the opponent "knows" we go there) and keeps away
from them. Here, at each node of the first NASH_ROUNDS rounds, the rows are our three moves and the columns the
opponents' Best-Reply Search replies (one living opponent tries one of its three moves while the others play their
first safe move, as in mm_brs); every cell is the value of the position after everyone moves. Nobody knows the
other's choice. MODE says how the matrix is read:

- "nash" (Saffidine, Finnsson & Buro, AAAI 2012): the value of the zero-sum matrix game, our best mixture of moves
  against the worst column chosen without seeing it (`nb_matrix_game`). It lies between the paranoid value (we move
  first) and the reverse order's. At the root we play the move with the largest weight in the mixture. Every cell is
  searched: the paper's pruning (SMAB) saves far less than alpha-beta (Goofspiel 7: 3.4x fewer nodes, the same time),
  so this searches shallower than mm_brs_fast; NASH_ROUNDS = 1 keeps the matrix at the root only and mm_brs_fast's
  paranoid alpha-beta below it.
- "table" (experiments/2026-11-12-opponent-model): each opponent's three moves weighted by the P(straight) table,
  whatever our move (agents/mm_table/opponents.py); a row is worth its worst opponent in expectation, and we take the
  best row. Rows are cut as soon as one opponent's expectation falls to the best row so far.
- "net": as "table", with each opponent's three moves weighted by agents/mm_brs_opp's opponent net (softmax over its
  free moves), and the opponents that do not branch playing the net's most likely move instead of their first safe
  one (BRS+, as mm_brs_opp). Weights: MM_SM_OPP, by default agents/mm_brs_opp/weights/opp1.npz.

The rest is mm_brs_fast's: all living opponents nearest first, the fill once sealed off, 0.75 s per move, iterative
deepening keeping the last depth that finished, the clock read before every evaluation.
"""

import os
import time
from pathlib import Path

import numpy as np

from agents.mm_brs_fast.search import WIN, first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from agents.mm_table.opponents import TABLE, root_prev
from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit, objmode
from tron.optimized.features import CHANNELS, nb_rider_window, nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

MODE = "nash"          # "nash", "table" or "net"
NASH_ROUNDS = 64       # rounds from the root searched as matrices; below them mm_brs_fast's paranoid alpha-beta
_MODES = {"nash": 0, "table": 1, "net": 2}
_EPS = 1e-9
WINDOW = 15            # the opponent net's input (agents/mm_brs_opp): the rider's 15x15 window,
AHEAD = 9              # its free moves and its free cells straight ahead, counted up to 9
OPP_DEFAULT = Path(__file__).resolve().parents[1] / "mm_brs_opp" / "weights" / "opp1.npz"


def load_opp(path):
    """agents/mm_brs_opp's weights (mu, sd, w1, b1, w2, b2, w3, b3); read here so that its search, which compiles
    at import, is not imported."""
    d = np.load(path)
    return tuple(np.ascontiguousarray(d[k], np.float64) for k in ("mu", "sd", "w1", "b1", "w2", "b2", "w3", "b3"))


OPP = load_opp(os.environ.get("MM_SM_OPP") or OPP_DEFAULT)


def policy(board, heads, heading, alive, me, u, mode=None):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))
    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, len(alive))
    prev = root_prev(board, heads, heading, me)
    if not team:
        return best
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_), heads[others],
             prev[riders])
    for depth in range(1, base.MAX_DEPTH + 1):
        try:
            move, value = search(state, depth, mode)
        except base.OutOfTime:
            break
        best = move
        if abs(value) >= base.WIN:
            break
    return best


def search(state, depth, mode=None, nash_rounds=None):
    """(our move, value) of the simultaneous-move search `depth` rounds deep; raises base.OutOfTime."""
    board, heads, heading, alive, others, prev = state
    R = len(alive)
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    moves = np.zeros((depth + 1, R), np.int64)
    undo = np.empty((depth + 1, R, UNDO_COLUMNS), np.int32)
    prevs = np.zeros((depth + 1, R), np.int64)
    prevs[depth] = prev
    scores = np.zeros(3)
    ctl = np.zeros(2, np.int64)
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    value = _node(board.copy(), all_heads, heading.astype(np.int8), all_alive, R, depth, depth,
                  _MODES[mode or MODE], max(1, NASH_ROUNDS if nash_rounds is None else nash_rounds), prevs, moves,
                  undo, base.deadline, -np.inf, np.inf, ctl, scores, TABLE, OPP, win)
    if ctl[0]:
        raise base.OutOfTime
    return int(np.argmax(scores)), value


@njit
def nb_matrix_game(m, rows, cols, p):
    """The value of the zero-sum matrix game m[:rows, :cols] for the row player (max), rows <= 3; p gets its
    optimal mixture. The maximum of a concave piecewise-linear function on the simplex is at a vertex of its pieces:
    a pure row, a mixture of two rows equalizing two columns, or of three rows equalizing three."""
    best = -np.inf
    q = np.zeros(3)
    for i in range(rows):                                   # pure rows
        q[:] = 0.0
        q[i] = 1.0
        v = _guaranteed(m, rows, cols, q)
        if v > best:
            best = v
            p[:] = q
    for i in range(rows):                                   # two rows, two columns equal
        for k in range(i + 1, rows):
            for j in range(cols):
                for l in range(j + 1, cols):
                    den = (m[i, j] - m[k, j]) - (m[i, l] - m[k, l])
                    if abs(den) < _EPS:
                        continue
                    x = (m[k, l] - m[k, j]) / den               # weight of row i
                    if x < -_EPS or x > 1 + _EPS:
                        continue
                    x = min(max(x, 0.0), 1.0)
                    q[:] = 0.0
                    q[i], q[k] = x, 1.0 - x
                    v = _guaranteed(m, rows, cols, q)
                    if v > best + _EPS:
                        best = v
                        p[:] = q
    if rows == 3:                                           # three rows, three columns equal
        for j in range(cols):
            for l in range(j + 1, cols):
                for s in range(l + 1, cols):
                    # q0 m0j + q1 m1j + q2 m2j = ... for columns j, l, s, with q0 + q1 + q2 = 1
                    a11, a12 = m[0, j] - m[2, j] - m[0, l] + m[2, l], m[1, j] - m[2, j] - m[1, l] + m[2, l]
                    a21, a22 = m[0, j] - m[2, j] - m[0, s] + m[2, s], m[1, j] - m[2, j] - m[1, s] + m[2, s]
                    b1, b2 = m[2, l] - m[2, j], m[2, s] - m[2, j]
                    det = a11 * a22 - a12 * a21
                    if abs(det) < _EPS:
                        continue
                    q0 = (b1 * a22 - a12 * b2) / det
                    q1 = (a11 * b2 - b1 * a21) / det
                    q2 = 1.0 - q0 - q1
                    if q0 < -_EPS or q1 < -_EPS or q2 < -_EPS:
                        continue
                    q[0], q[1], q[2] = max(q0, 0.0), max(q1, 0.0), max(q2, 0.0)
                    q /= q.sum()
                    v = _guaranteed(m, rows, cols, q)
                    if v > best + _EPS:
                        best = v
                        p[:] = q
    return best


@njit
def _guaranteed(m, rows, cols, q):
    """min over columns of the mixture q's expected value."""
    worst = np.inf
    for j in range(cols):
        v = 0.0
        for i in range(rows):
            v += q[i] * m[i, j]
        worst = min(worst, v)
    return worst


@njit
def _now():
    with objmode(t="float64"):
        t = time.perf_counter()
    return t


@njit
def _safe_move(board, heads, heading, i):
    n = board.shape[0]
    for move in range(3):
        h = (heading[i] + TURN[move]) % 4
        if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
            return move
    return 0


@njit
def _evaluate(board, all_heads, all_alive, R, depth, ctl, deadline):
    """As mm_brs_fast's: win / loss (sooner is bigger) or draw, otherwise our territory minus the opponents'."""
    if _now() > deadline:
        ctl[0] = 1
        return 0.0
    if not all_alive[0]:
        return 0.0 if not all_alive[1:R].any() else -WIN - depth
    if not all_alive[1:R].any():
        return WIN + depth
    counts = nb_territory(board, all_heads, all_alive)
    total = 0
    for i in range(1, R):
        total += counts[i]
    return float(counts[0] - total)


@njit
def _move_probs(board, heads, heading, prev, i, table):
    """agents/mm_table/opponents.py's move_probs, copied here: that module compiles with Numba directly, outside
    tron/optimized/_jit's cache folder, and calling it from this cached recursive function crashed on reload."""
    n = board.shape[0]
    r, c = heads[i, 0], heads[i, 1]
    free = np.zeros(3, np.bool_)
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        free[m] = board[(r + DR[h]) % n, (c + DC[h]) % n] == 0
    probs = np.zeros(3)
    count = free.sum()
    if count == 0:
        return probs
    if count == 1 or not free[0]:
        for m in range(3):
            if free[m]:
                probs[m] = 1.0 / count
        return probs
    d = 0
    while d < 9 and board[(r + DR[heading[i]] * (d + 1)) % n, (c + DC[heading[i]] * (d + 1)) % n] == 0:
        d += 1
    bucket = 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4
    p = table[prev[i], count - 2, bucket]
    probs[0] = p
    for m in (1, 2):
        if free[m]:
            probs[m] = (1.0 - p) / (count - 1)
    return probs


@njit
def _net_probs(board, heads, heading, alive, i, weights, win):
    """Rider i's move probabilities by the opponent net: agents/mm_brs_opp's predict_logits, copied here (a cached
    recursive function calling another agent's compiled functions crashed on reload), softmax over the free moves.
    One free move: that one; none: all zero."""
    mu, sd, w1, b1, w2, b2, w3, b3 = weights
    n = board.shape[0]
    free = np.zeros(3, np.bool_)
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        free[m] = board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0
    probs = np.zeros(3)
    count = free.sum()
    if count < 2:
        for m in range(3):
            if free[m]:
                probs[m] = 1.0
        return probs
    nb_rider_window(board, heads, heading, alive, i, win)
    flat = win.ravel()
    cells = flat.shape[0]
    h0 = heading[i]
    ahead = 0
    while ahead < AHEAD and board[(heads[i, 0] + DR[h0] * (ahead + 1)) % n, (heads[i, 1] + DC[h0] * (ahead + 1)) % n] == 0:
        ahead += 1
    h1 = b1.copy()
    for k in range(cells):                       # window cells are 0/1 and unstandardised: add the rows of the set ones
        if flat[k]:
            h1 += w1[k]
    h1 += ((count - mu[cells]) / sd[cells]) * w1[cells]
    h1 += ((ahead / AHEAD - mu[cells + 1]) / sd[cells + 1]) * w1[cells + 1]
    h1 = np.maximum(h1, 0.0)
    h2 = b2.copy()
    for k in range(h1.shape[0]):
        if h1[k] != 0.0:
            h2 += h1[k] * w2[k]
    h2 = np.maximum(h2, 0.0)
    z = b3.copy()
    for k in range(h2.shape[0]):
        if h2[k] != 0.0:
            z += h2[k] * w3[k]
    top = -np.inf
    for m in range(3):
        if free[m]:
            top = max(top, z[m])
    total = 0.0
    for m in range(3):
        if free[m]:
            probs[m] = np.exp(z[m] - top)
            total += probs[m]
    return probs / total


@njit
def _node(board, all_heads, heading, all_alive, R, depth, top, mode, nash_rounds, prevs, moves, undo, deadline,
          alpha, beta, ctl, scores, table, opp, win):
    """Our node `depth` rounds from the leaves (`top` at the root): the matrix of our moves against the BRS replies,
    read by `mode`; past the first `nash_rounds` rounds, mm_brs's paranoid alpha-beta (without its move ordering).
    One self-recursive function: a cached recursive function calling other recursive or foreign-cached functions
    crashed when Numba loaded it back from its cache."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        return _evaluate(board, all_heads, all_alive, R, depth, ctl, deadline)
    if top - depth >= nash_rounds:                      # mm_brs's max node with its BRS min node inline
        heads = all_heads[:R]
        alive = all_alive[:R]
        mv = moves[depth]
        rec = undo[depth]
        value = -np.inf
        for my_move in range(3):
            mv[0] = my_move
            for i in range(1, R):
                mv[i] = _safe_move(board, heads, heading, i) if alive[i] else 0
            v, b = np.inf, beta
            for i in range(1, R):
                if not alive[i]:
                    continue
                keep = mv[i]
                stop = False
                for m in range(3):
                    mv[i] = m
                    nb_step_undoable(board, heads, heading, alive, mv, rec)
                    w = _node(board, all_heads, heading, all_alive, R, depth - 1, top, mode, nash_rounds, prevs, moves,
                              undo, deadline, alpha, b, ctl, scores, table, opp, win)
                    nb_undo_step(board, heads, heading, alive, rec)
                    if ctl[0]:
                        mv[i] = keep
                        return 0.0
                    v = min(v, w)
                    if v <= alpha:
                        stop = True
                        break
                    b = min(b, v)
                mv[i] = keep
                if stop:
                    break
            value = max(value, v)
            if value >= beta:
                break
            alpha = max(alpha, value)
        return value
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = moves[depth]
    rec = undo[depth]
    prev = prevs[depth]
    living = 0
    for i in range(1, R):
        if alive[i]:
            living += 1
    cols = 3 * living
    safe = np.zeros(R, np.int64)
    for i in range(1, R):
        if alive[i]:
            safe[i] = _safe_move(board, heads, heading, i)
    probs = np.zeros((R, 3))
    if mode == 1:
        for i in range(1, R):
            if alive[i]:
                pr = _move_probs(board, heads, heading, prev, i, table)
                if pr.sum() == 0.0:
                    pr[0] = 1.0                         # no free move: it dies whatever it plays
                probs[i] = pr
    elif mode == 2:
        for i in range(1, R):
            if alive[i]:
                pr = _net_probs(board, heads, heading, all_alive, i, opp, win)
                if pr.sum() == 0.0:
                    pr[0] = 1.0                         # no free move: it dies whatever it plays
                probs[i] = pr
                safe[i] = int(np.argmax(pr))            # the non-branching opponents play the net's move (BRS+)
    matrix = np.zeros((3, cols))
    row_value = np.full(3, -np.inf)
    best_row = -np.inf
    for row in range(3):
        worst = np.inf
        cut = False
        for k in range(living):
            who, seen = 0, 0
            for i in range(1, R):                       # the k-th living opponent
                if alive[i]:
                    if seen == k:
                        who = i
                        break
                    seen += 1
            expected = 0.0
            for m in range(3):
                if mode >= 1 and probs[who, m] == 0.0:
                    continue                            # a move the model never plays: it changes nothing
                mv[0] = row
                for i in range(1, R):
                    mv[i] = safe[i] if alive[i] else 0
                mv[who] = m
                for i in range(R):
                    prevs[depth - 1, i] = 1 if mv[i] != 0 else 0
                nb_step_undoable(board, heads, heading, alive, mv, rec)
                v = _node(board, all_heads, heading, all_alive, R, depth - 1, top, mode, nash_rounds, prevs, moves,
                          undo, deadline, -np.inf, np.inf, ctl, scores, table, opp, win)
                nb_undo_step(board, heads, heading, alive, rec)
                if ctl[0]:
                    return 0.0
                matrix[row, 3 * k + m] = v
                expected += probs[who, m] * v
            if mode >= 1:
                worst = min(worst, expected)
                if worst <= best_row:
                    cut = True
                    break                               # this row is already no better than the best one
        if mode >= 1:
            row_value[row] = -np.inf if cut else worst  # a cut row is never chosen, not even on a tie
            best_row = max(best_row, worst)
    if mode >= 1:
        if depth == top:
            scores[:] = row_value
        return best_row
    p = np.zeros(3)
    value = nb_matrix_game(matrix, 3, cols, p)
    if depth == top:
        scores[:] = p
    return value



def _compile():
    board = np.zeros((8, 8), np.uint8)
    heads = np.array([[1, 1], [5, 5]], np.int32)
    board[1, 1] = board[5, 5] = 1
    state = (board, heads, np.zeros(2, np.int8), np.ones(2, np.bool_), np.zeros((0, 2), np.int32),
             np.zeros(2, np.int64))
    saved = base.deadline
    base.deadline = time.perf_counter() + 60.0
    for mode in _MODES:
        search(state, 2, mode, 64)
        search(state, 2, mode, 1)
    nb_matrix_game(np.zeros((3, 3)), 3, 3, np.zeros(3))
    base.deadline = saved


_compile()     # at import, never inside play()
