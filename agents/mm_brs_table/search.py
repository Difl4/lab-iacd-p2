"""agents/mm_brs, with the other riders' moves from the P(straight) table (agents/mm_table/opponents.py).

Best-Reply Search tries, at the opponents' turn, one opponent at a time: its moves are the branches, and every
other opponent plays one fixed move meanwhile. Two changes:

1. BRS+ with the table: the opponents that do not branch play their most likely move by the table, not the first
   move that does not crash (Esser et al., BRS+: the others play the move a move ordering puts first).
2. Unlikely replies cut: a branching opponent only tries the moves the table gives at least CUT (and always its
   most likely one). Turning off an open road after going straight is ~1-4%, so most riders far from walls branch
   once instead of three times, and the search reaches deeper in the same time.

The time per move adapts to the machine (agents/mm_table/clock.py), and the value, the deadline check and the
state are agents/mm_table's (with every opponent in the "team").
"""

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all.search import MAX_DEPTH, WIN, OutOfTime
from agents.mm_table import clock
from agents.mm_table import search as table_search
from agents.mm_table.opponents import TABLE, move_probs, predicted_move, root_prev
from tron.optimized.fill import nb_fill_move, nb_isolated

CUT = 0.05         # replies the table gives less than this are not searched

best_moves = {}    # path from the root -> the branch (opponent * 3 + move) found best there


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))     # sealed off: fill, no search
    table_search.stop = clock.deadline()
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, board.shape[0], len(alive))      # every living opponent, nearest first
    if not team:
        return best
    riders = [me, *team]
    prev = root_prev(board, heads, heading, me)[riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), prev, len(riders))
    best_moves.clear()
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value) >= WIN:
            break                 # a sure win or loss: searching deeper cannot change it
    clock.finished(table_search.stop)
    return best


def search(state, depth):
    """(best move, its value) of an alpha-beta Best-Reply Search `depth` rounds deep."""
    value = max_value(state, depth, -np.inf, np.inf, ())
    return best_moves[()], value


def ordered(branches, path):
    """`branches` with the one remembered at `path` first."""
    guess = best_moves.get(path)
    return branches if guess not in branches else [guess] + [b for b in branches if b != guess]


def max_value(state, depth, alpha, beta, path):
    """Our turn: the best value over our three moves, stopping once it reaches beta."""
    alive = state[3]
    if depth == 0 or not alive[0] or not alive[1:].any():
        return table_search.evaluate(state, depth)
    value, best = -np.inf, None
    for move in ordered([0, 1, 2], path):
        v = min_value(state, depth, move, alpha, beta, path + (move,))
        if v > value:
            value, best = v, move
        if value >= beta:
            break                 # the opponents already have a reply that keeps us below this
        alpha = max(alpha, value)
    best_moves[path] = best
    return value


def min_value(state, depth, my_move, alpha, beta, path):
    """The opponents' turn, knowing our move: the worst value for us over one opponent's likely replies at a
    time (nearest opponent first), the others playing their most likely move."""
    board, heads, heading, alive, prev, _ = state
    default = np.zeros(len(alive), np.int64)          # dead riders do not move
    default[0] = my_move
    branches = []
    living = [i for i in range(1, len(alive)) if alive[i]]
    for i in living:
        default[i] = predicted_move(board, heads, heading, prev, i, TABLE)
        probs = move_probs(board, heads, heading, prev, i, TABLE)
        branches += [3 * i + m for m in range(3) if probs[m] >= CUT]     # the most likely move is always >= 1/3
    if not branches:                                  # every opponent is about to crash: one line, no choice
        branches = [3 * living[0]]
    value, best = np.inf, None
    for branch in ordered(branches, path):
        moves = default.copy()
        moves[branch // 3] = branch % 3
        v = max_value(table_search.result(state, moves), depth - 1, alpha, beta, path + (branch,))
        if v < value:
            value, best = v, branch
        if value <= alpha:
            break                 # we already have a move worth at least this
        beta = min(beta, value)
    best_moves[path] = best
    return value
