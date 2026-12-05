"""agents/mm_brs, with the whole search compiled by Numba and played on one board by making and undoing moves.

The search is the same: Best-Reply Search over all living opponents, nearest first; in each opponent node every
opponent tries its three moves while the others play their first safe move (BRS+); alpha-beta; the best move or
branch found at every node of one depth is tried first at the next; iterative deepening within 0.75 s; the endgame
fill once sealed off. At a fixed depth it picks the same move with the same value and remembers the same best
branches as agents/mm_brs (tests/test_mm_brs_fast.py); only the time per node changes.

What changes is how a node is reached:
- agents/mm_brs copies the board and the riders at every node (`base.result`). Here one board is changed in place
  by `nb_step_undoable` and put back by `nb_undo_step` after the child is searched (make/unmake instead of
  copy-make).
- The tree walk is one recursive compiled function (`_max_node`) instead of Python functions, lists and tuples.
- The best move remembered at each path (agents/mm_brs's `best_moves` dict, keyed by the path's tuple) is a tree of
  node indices: `_child[node, k]` is the node reached by move or branch k, `_best[node]` the index found best there.
- The clock is read before every evaluation, as before, from inside the compiled code (`objmode`); running out of
  time sets a flag that unwinds the search, since compiled code cannot catch an exception.
"""

import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit, objmode
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

MAX_RIDERS = 17                # the most riders a game has here: us and up to 16 opponents
WIDTH = 3 * (MAX_RIDERS - 1)   # branches of an opponent node: three moves for each opponent
NODES = 1 << 17                # remembered nodes per move of the game; past that, deeper nodes are not remembered
WIN = float(base.WIN)

_child = np.full((NODES, WIDTH), -1, np.int32)   # node reached from a node by move / branch k, -1 not yet
_best = np.full(NODES, -1, np.int16)             # index of the best move / branch found at a node, -1 none
_ctl = np.zeros(2, np.int64)                     # [ran out of time, nodes in use]


def policy(board, heads, heading, alive, me, u):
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
            move, value = search(state, depth)
        except base.OutOfTime:
            break
        best = move
        if abs(value) >= base.WIN:
            break
    return best


def clear():
    """Forget the best moves remembered for the previous move of the game."""
    used = max(int(_ctl[1]), 1)
    _child[:used] = -1
    _best[:used] = -1
    _ctl[:] = (0, 1)              # node 0 is the root


def search(state, depth):
    """(best move, value) of the BRS alpha-beta `depth` rounds deep, on a copy of the board; raises
    base.OutOfTime when the deadline passes first."""
    board, heads, heading, alive, others = state
    R = len(alive)
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    moves = np.zeros((depth + 1, R), np.int64)
    undo = np.empty((depth + 1, R, UNDO_COLUMNS), np.int32)
    value = _max_node(board.copy(), all_heads, heading.astype(np.int8), all_alive, R, depth, -np.inf, np.inf, 0,
                      _child, _best, _ctl, moves, undo, base.deadline)
    if _ctl[0]:
        raise base.OutOfTime
    return (int(_best[0]) if _best[0] >= 0 else 0), value


def remembered():
    """The remembered best moves as agents/mm_brs keeps them: {path tuple: index} (for the tests)."""
    out, todo = {}, [(0, ())]
    while todo:
        node, path = todo.pop()
        if _best[node] >= 0:
            out[path] = int(_best[node])
        for k in range(WIDTH):
            if _child[node, k] >= 0:
                todo.append((int(_child[node, k]), path + (k,)))
    return out


@njit
def _now():
    with objmode(t="float64"):
        t = time.perf_counter()
    return t


@njit
def _child_of(node, k, child, ctl):
    """The node reached from `node` by index k, made now if new; -1 (not remembered) once the table is full, or for
    an index past its width, with more than MAX_RIDERS riders: compiled code does not check bounds."""
    if node < 0 or k >= child.shape[1]:
        return -1
    c = child[node, k]
    if c < 0 and ctl[1] < child.shape[0]:
        c = ctl[1]
        ctl[1] += 1
        child[node, k] = c
    return c


@njit
def _ordered(t, guess, count):
    """The t-th index of 0 .. count-1 with the remembered guess first."""
    if guess < 0 or guess >= count:
        return t
    if t == 0:
        return guess
    return t - 1 if t - 1 < guess else t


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
def _max_node(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo,
              deadline):
    """Our turn (agents/mm_brs max_value), with the opponents' node (min_value) for each of our moves inline."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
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
        # the opponents' node: each living opponent tries its three moves, the others play their first safe move
        mv[0] = my_move
        living = 0
        for i in range(1, R):
            mv[i] = 0
            if alive[i]:
                mv[i] = _safe_move(board, heads, heading, i)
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
                          moves, undo, deadline)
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
    clear()
    search(state, 2)
    clear()
    base.deadline = saved


_compile()     # at import, never inside play()
