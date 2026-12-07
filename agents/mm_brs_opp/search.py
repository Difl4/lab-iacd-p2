"""agents/mm_brs_fast with an opponent model: in the opponents' node, the opponents that do not branch play the move a
small net predicts for them, instead of their first safe move (BRS+, Esser et al.: the non-branching opponents play
the move an ordering puts first). Everything else is mm_brs_fast's: the branching opponent still tries its three
moves, the leaf is territory, the same alpha-beta, iterative deepening and remembered best branches.

The net (experiments/2026-12-05-mm-learned-leaf, opp_fit.py) reads the rider's 15x15 window (trails, the other
heads, the cells they can enter next, turned to face up: tron.optimized.features.nb_rider_window), its free moves and
its free cells straight ahead, and says which of its free moves it plays. Trained on the riders of 1 530 games of 8
mm_brs_fast at depth 1, it picks the move played 93.8% of the time on held-out games (first safe move 90.3%), and 45%
of the turns (3%).

Weights: MM_OPP, by default weights/opp1.npz (mu, sd, w1, b1, w2, b2, w3, b3; inputs the 675 window cells, then the
number of free moves and the free cells ahead / 9).

MM_OPP_VALUE (off by default): a weights file of agents/mm_brs_value's learned leaf, used in place of territory (both
nets at once). Off, the leaf is mm_brs_fast's territory.
"""

import os
import time
from pathlib import Path

import numpy as np

from agents.mm_brs_fast.search import _best, _child, _child_of, _ctl, _evaluate, _ordered, _safe_move, clear
from agents.mm_brs_value.search import _evaluate as _learned_evaluate
from agents.mm_brs_value.search import weights_from
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit
from tron.optimized.features import CHANNELS, nb_rider_window
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

DEFAULT = Path(__file__).resolve().parent / "weights" / "opp1.npz"
WINDOW = 15
AHEAD = 9                         # free cells straight ahead are counted up to this many


def load_opp(path):
    d = np.load(path)
    return tuple(np.ascontiguousarray(d[k], np.float64) for k in ("mu", "sd", "w1", "b1", "w2", "b2", "w3", "b3"))


WEIGHTS = load_opp(os.environ.get("MM_OPP") or DEFAULT)
LEARNED = bool(os.environ.get("MM_OPP_VALUE"))               # the learned leaf instead of territory
VALUE = weights_from("MM_OPP_VALUE")                          # (agents/mcts/weights/value_basic.npz when unset: unused)


def policy(board, heads, heading, alive, me, u, weights=None, use=True):
    weights = WEIGHTS if weights is None else weights
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))
    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, len(alive))
    if not team:
        return best
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_), heads[others])
    clear()
    for depth in range(1, base.MAX_DEPTH + 1):
        try:
            move, value = search(state, depth, weights, use)
        except base.OutOfTime:
            break
        best = move
        if abs(value) >= base.WIN:
            break
    return best


def search(state, depth, weights=None, use=True):
    """(best move, value) of the BRS alpha-beta `depth` rounds deep, on a copy of the board; raises
    base.OutOfTime when the deadline passes first. use=False: mm_brs_fast's search exactly (first safe moves)."""
    weights = WEIGHTS if weights is None else weights
    board, heads, heading, alive, others = state
    R = len(alive)
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    moves = np.zeros((depth + 1, R), np.int64)
    undo = np.empty((depth + 1, R, UNDO_COLUMNS), np.int32)
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    value = _max_node(board.copy(), all_heads, heading.astype(np.int8), all_alive, R, depth, -np.inf, np.inf, 0,
                      _child, _best, _ctl, moves, undo, base.deadline, weights, use, win, LEARNED, VALUE)
    if _ctl[0]:
        raise base.OutOfTime
    return (int(_best[0]) if _best[0] >= 0 else 0), value


@njit
def predict_logits(board, heads, heading, alive, i, weights, win):
    """The net's score of each of rider i's three moves (any move; the caller keeps the free ones)."""
    mu, sd, w1, b1, w2, b2, w3, b3 = weights
    n = board.shape[0]
    nb_rider_window(board, heads, heading, alive, i, win)
    flat = win.ravel()
    cells = flat.shape[0]
    free = 0
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
            free += 1
    h0 = heading[i]
    ahead = 0
    while ahead < AHEAD and board[(heads[i, 0] + DR[h0] * (ahead + 1)) % n, (heads[i, 1] + DC[h0] * (ahead + 1)) % n] == 0:
        ahead += 1
    h1 = b1.copy()
    for k in range(cells):                       # window cells are 0/1 and unstandardised: add the rows of the set ones
        if flat[k]:
            h1 += w1[k]
    h1 += ((free - mu[cells]) / sd[cells]) * w1[cells]
    h1 += ((ahead / AHEAD - mu[cells + 1]) / sd[cells + 1]) * w1[cells + 1]
    h1 = np.maximum(h1, 0.0)
    return _dense(np.maximum(_dense(h1, w2, b2), 0.0), w3, b3)


@njit
def _dense(x, w, b):
    """x @ w + b, in loops (numba's @ needs scipy's BLAS)."""
    out = b.copy()
    for k in range(x.shape[0]):
        if x[k] != 0.0:
            out += x[k] * w[k]
    return out


@njit
def predicted_move(board, heads, heading, alive, i, weights, win):
    """Rider i's most likely free move by the net; its first safe move when it has fewer than two free moves."""
    n = board.shape[0]
    free = np.zeros(3, np.bool_)
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        free[m] = board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0
    if free.sum() < 2:
        return _safe_move(board, heads, heading, i)
    z = predict_logits(board, heads, heading, alive, i, weights, win)
    best, top = -1, -np.inf
    for m in range(3):
        if free[m] and z[m] > top:
            best, top = m, z[m]
    return best


@njit
def _max_node(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo,
              deadline, weights, use, win, learned, value_weights):
    """Our turn (agents/mm_brs_fast _max_node), the non-branching opponents playing the net's move when `use`, the
    leaf mm_brs_value's learned one when `learned`."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        if learned:
            return _learned_evaluate(board, all_heads, heading, all_alive, R, depth, ctl, deadline, value_weights)
        return _evaluate(board, all_heads, all_alive, R, depth, ctl, deadline)
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = moves[depth]
    rec = undo[depth]
    guess = best[node] if node >= 0 else -1
    value, best_move = -np.inf, -1
    for t in range(3):
        my_move = _ordered(t, guess, 3)
        opp = _child_of(node, my_move, child, ctl)
        mv[0] = my_move
        living = 0
        for i in range(1, R):
            mv[i] = 0
            if alive[i]:
                mv[i] = predicted_move(board, heads, heading, alive, i, weights, win) if use \
                    else _safe_move(board, heads, heading, i)
                living += 1
        count = 3 * living
        opp_guess = best[opp] if opp >= 0 else -1
        v, best_branch = np.inf, -1
        b = beta
        for s in range(count):
            branch = _ordered(s, opp_guess, count)
            k, who = branch // 3, 0
            for i in range(1, R):                 # the (branch // 3)-th living opponent
                if alive[i]:
                    if k == 0:
                        who = i
                        break
                    k -= 1
            keep = mv[who]
            mv[who] = branch % 3
            nxt = _child_of(opp, branch, child, ctl) if depth > 1 else -1     # a leaf remembers nothing
            nb_step_undoable(board, heads, heading, alive, mv, rec)
            w = _max_node(board, all_heads, heading, all_alive, R, depth - 1, alpha, b, nxt, child, best, ctl,
                          moves, undo, deadline, weights, use, win, learned, value_weights)
            nb_undo_step(board, heads, heading, alive, rec)
            mv[who] = keep
            if ctl[0]:
                return 0.0
            if w < v:
                v, best_branch = w, branch
            if v <= alpha:
                break
            b = min(b, v)
        if opp >= 0:
            best[opp] = best_branch
        if v > value:
            value, best_move = v, my_move
        if value >= beta:
            break
        alpha = max(alpha, value)
    if node >= 0:
        best[node] = best_move
    return value


def _compile():
    board = np.zeros((8, 8), np.uint8)
    heads = np.array([[1, 1], [5, 5]], np.int32)
    board[1, 1] = board[5, 5] = 1
    state = (board, heads, np.zeros(2, np.int8), np.ones(2, np.bool_), np.zeros((0, 2), np.int32))
    nb_isolated(board, heads, state[3], 0)
    nb_fill_move(board, heads, state[2], 0)
    saved = base.deadline
    base.deadline = time.perf_counter() + 60.0
    for use in (True, False):
        clear()
        search(state, 2, use=use)
    clear()
    base.deadline = saved


_compile()     # at import, never inside play()
