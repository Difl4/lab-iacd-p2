"""agents/mm_brs_fast with the search spread over the machine's cores: Young Brothers Wait (YBWC) at the root's
opponent nodes.

The search is the same BRS+ alpha-beta with iterative deepening within 0.75 s. What changes is the opponents' node
right under each of our root moves: its first branch (the one remembered best at the previous depth, the "eldest
brother") is searched alone, as before; its other branches (20 with 8 riders, 45 with 16) are then searched at once,
one per core, each on its own copy of the board, with the eldest's value as beta. A branch that starts after others
have finished takes the lowest value found so far as beta (a valid bound: Feldmann et al. 1989's shared bound). Our
three root moves stay in order, so each one's alpha is the best of the ones before.

At a fixed depth this returns the same move and value as agents/mm_brs_fast (tests/test_mm_brs_par.py): a branch
searched with a wider window than the sequential one returns the same value when that value decides anything. Only
the remembered best branch can differ, between branches of equal value, which changes the order tried at the next
depth, not its result.

- The remembered tree (`_child`, `_best`) is shared. Branches never share a node, so only the counter that hands out
  new nodes is atomic (tron.optimized._jit.atomic_add).
- The clock: compiled threads cannot read Python's clock without the GIL, so a timer thread sets the out-of-time
  flag at the deadline, and the search reads it (atomically) before every evaluation, where mm_brs_fast read the clock.
- MM_THREADS sets the number of cores (default: Numba's, the machine's).
"""

import os
import threading
import time

import numpy as np

from agents.mm_brs_fast.search import WIDTH, _ordered, _safe_move
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.optimized._jit import atomic_add, njit, prange
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

NODES = 1 << 17
WIN = float(base.WIN)

_child = np.full((NODES, WIDTH), -1, np.int32)
_best = np.full(NODES, -1, np.int16)
_ctl = np.zeros(2, np.int64)                     # [out of time, nodes in use]

if os.environ.get("MM_THREADS"):
    import numba
    numba.set_num_threads(int(os.environ["MM_THREADS"]))


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))
    timer = threading.Timer(base.TIME_LIMIT, _stop)
    timer.start()
    try:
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
    finally:
        timer.cancel()


def _stop():
    _ctl[0] = 1


def clear():
    """Forget the best moves remembered for the previous move of the game, and the out-of-time flag."""
    used = min(max(int(_ctl[1]), 1), NODES)
    _child[:used] = -1
    _best[:used] = -1
    _ctl[:] = (0, 1)


def search(state, depth):
    """(best move, value) of the BRS alpha-beta `depth` rounds deep, on a copy of the board; raises
    base.OutOfTime when the flag is set first (by the timer, or by hand in the tests)."""
    board, heads, heading, alive, others = state
    R = len(alive)
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    value = _root(board.copy(), all_heads, heading.astype(np.int8), all_alive, R, depth, _child, _best, _ctl)
    if _ctl[0]:
        raise base.OutOfTime
    return (int(_best[0]) if _best[0] >= 0 else 0), value


def remembered():
    out, todo = {}, [(0, ())]
    while todo:
        node, path = todo.pop()
        if _best[node] >= 0:
            out[path] = int(_best[node])
        for k in range(WIDTH):
            if _child[node, k] >= 0:
                todo.append((int(_child[node, k]), path + (k,)))
    return out


@njit(nogil=True)
def _child_of(node, k, child, ctl):
    """As mm_brs_fast's, with the new node's index taken atomically: two branches never reach the same node, but
    they share the counter."""
    if node < 0 or k >= child.shape[1]:
        return -1
    c = child[node, k]
    if c < 0:
        c = atomic_add(ctl, 1, 1)
        if c >= child.shape[0]:
            return -1
        child[node, k] = c
    return c


@njit(nogil=True)
def _out_of_time(ctl):
    return atomic_add(ctl, 0, 0) != 0


@njit(nogil=True)
def _evaluate(board, all_heads, all_alive, R, depth, ctl):
    if _out_of_time(ctl):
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


@njit(nogil=True)
def _who(alive, R, branch):
    """The rider that branch moves: the (branch // 3)-th living opponent."""
    k = branch // 3
    for i in range(1, R):
        if alive[i]:
            if k == 0:
                return i
            k -= 1
    return 0


@njit(nogil=True)
def _max_node(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo):
    """mm_brs_fast's _max_node, sequential, with the flag in place of the clock."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        return _evaluate(board, all_heads, all_alive, R, depth, ctl)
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
                mv[i] = _safe_move(board, heads, heading, i)
                living += 1
        count = 3 * living
        opp_guess = best[opp] if opp >= 0 else -1
        v, best_branch = np.inf, -1
        b = beta
        for s in range(count):
            branch = _ordered(s, opp_guess, count)
            who = _who(alive, R, branch)
            keep = mv[who]
            mv[who] = branch % 3
            nxt = _child_of(opp, branch, child, ctl) if depth > 1 else -1
            nb_step_undoable(board, heads, heading, alive, mv, rec)
            w = _max_node(board, all_heads, heading, all_alive, R, depth - 1, alpha, b, nxt, child, best, ctl,
                          moves, undo)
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


@njit(nogil=True)
def _branch(board, all_heads, heading, all_alive, R, depth, mv, branch, alpha, beta, opp, child, best, ctl):
    """One branch of a root opponents' node, searched on copies of everything it changes."""
    b = board.copy()
    h = all_heads.copy()
    d = heading.copy()
    a = all_alive.copy()
    m = mv.copy()
    who = _who(a, R, branch)
    m[who] = branch % 3
    moves = np.zeros((depth, R), np.int64)
    undo = np.empty((depth, R, UNDO_COLUMNS), np.int32)
    rec = np.empty((R, UNDO_COLUMNS), np.int32)
    nxt = _child_of(opp, branch, child, ctl) if depth > 1 else -1
    nb_step_undoable(b, h[:R], d, a[:R], m, rec)
    return _max_node(b, h, d, a, R, depth - 1, alpha, beta, nxt, child, best, ctl, moves, undo)


@njit(parallel=True, nogil=True)
def _root(board, all_heads, heading, all_alive, R, depth, child, best, ctl):
    """Our root node: the three moves in order; under each, the opponents' node with its eldest branch alone, then
    the others at once."""
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = np.zeros(R, np.int64)
    guess = best[0]
    alpha = -np.inf
    value, best_move = -np.inf, -1
    for t in range(3):
        my_move = _ordered(t, guess, 3)
        opp = _child_of(0, my_move, child, ctl)
        mv[0] = my_move
        living = 0
        for i in range(1, R):
            mv[i] = 0
            if alive[i]:
                mv[i] = _safe_move(board, heads, heading, i)
                living += 1
        count = 3 * living
        opp_guess = best[opp] if opp >= 0 else -1
        order = np.empty(count, np.int64)
        for s in range(count):
            order[s] = _ordered(s, opp_guess, count)
        found = np.full(count, np.inf)
        found[0] = _branch(board, all_heads, heading, all_alive, R, depth, mv, order[0], alpha, np.inf, opp,
                           child, best, ctl)
        if found[0] > alpha and not ctl[0]:
            for s in prange(1, count):
                b = found[0]
                for r in range(1, count):            # the lowest value found so far bounds this branch too
                    if found[r] < b:
                        b = found[r]
                found[s] = _branch(board, all_heads, heading, all_alive, R, depth, mv, order[s], alpha, b, opp,
                                   child, best, ctl)
        if ctl[0]:
            return 0.0
        v, best_branch = np.inf, -1                  # read in the sequential order, with its cut
        for s in range(count):
            if found[s] < v:
                v, best_branch = found[s], order[s]
            if v <= alpha:
                break
        if opp >= 0:
            best[opp] = best_branch
        if v > value:
            value, best_move = v, my_move
        alpha = max(alpha, value)
    best[0] = best_move
    return value


def _compile():
    board = np.zeros((8, 8), np.uint8)
    heads = np.array([[1, 1], [5, 5]], np.int32)
    board[1, 1] = board[5, 5] = 1
    state = (board, heads, np.zeros(2, np.int8), np.ones(2, np.bool_), np.zeros((0, 2), np.int32))
    nb_isolated(board, heads, state[3], 0)
    nb_fill_move(board, heads, state[2], 0)
    clear()
    search(state, 2)
    clear()


_compile()     # at import, never inside play()
