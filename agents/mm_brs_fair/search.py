"""agents/mm_brs_fast, with a bonus for keeping the battlefront open while we hold less than our fair share.

The search is the same; only the leaf changes: our territory - the opponents' + W * front * max(0, 1 - ours / fair).
`front` is how many pairs of adjacent cells join our territory to free cells that are not ours (0 once sealed off);
`fair` is the board's free cells over the living riders, taken once per move of the game. At the fair share the bonus
is gone, and closing ourselves in costs nothing. W = 0 is agents/mm_brs_fast.
"""

import time

import numpy as np

from agents.mm_brs_fast.search import WIN, _best, _child, _child_of, _ctl, _now, _ordered, _safe_move, clear
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.optimized._jit import njit
from tron.optimized.features import nb_territory_front
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

W = 2.0
_bonus = np.array([W, 1.0])     # [W, fair] of the move being searched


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
    _bonus[:] = W, max(1.0, (board == 0).sum() / alive.sum())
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
                      _child, _best, _ctl, moves, undo, base.deadline, _bonus)
    if _ctl[0]:
        raise base.OutOfTime
    return (int(_best[0]) if _best[0] >= 0 else 0), value


@njit
def _evaluate(board, all_heads, all_alive, R, depth, ctl, deadline, bonus):
    if _now() > deadline:
        ctl[0] = 1
        return 0.0
    if not all_alive[0]:
        return 0.0 if not all_alive[1:R].any() else -WIN - depth
    if not all_alive[1:R].any():
        return WIN + depth
    counts, front = nb_territory_front(board, all_heads, all_alive, 0)
    total = 0
    for i in range(1, R):
        total += counts[i]
    return counts[0] - total + bonus[0] * front * max(0.0, 1.0 - counts[0] / bonus[1])


@njit
def _max_node(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo,
              deadline, bonus):
    """Our turn (agents/mm_brs_fast _max_node), with the opponents' node for each of our moves inline."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        return _evaluate(board, all_heads, all_alive, R, depth, ctl, deadline, bonus)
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
                          moves, undo, deadline, bonus)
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
