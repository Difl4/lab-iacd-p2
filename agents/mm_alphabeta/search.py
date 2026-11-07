"""agents/minimax with alpha-beta pruning: the same move, fewer positions evaluated.

Everything but the search is a copy of agents/minimax/search.py (agents never import each other).
The search carries two bounds along the path (AIMA 4th ed., section 5.2.3 and figure 5.7):
alpha, the value we are already sure of, and beta, the most the opponent will already let us have.
Once a node's value falls outside (alpha, beta) its remaining moves cannot change the decision at
the root, so they are skipped.

Ties go to the first move in forward, left, right order; `u` is unused.
"""

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.standard.rules import step

from tron.optimized.features import nb_territory

DEPTH = 1          # rounds searched: one round is our move plus the opponent's reply
WIN = 10 ** 6      # value of a won position, above any territory difference


def policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    opp = nearest_opponent(heads, alive, me, n)
    if opp is None:
        return first_safe_move(board, heads, heading, me)
    pair = [me, opp]
    state = (board, heads[pair], heading[pair], np.ones(2, dtype=np.bool_))   # rider 0 us, 1 them
    best, alpha = 0, -np.inf
    for move in range(3):
        value = min_value(state, DEPTH, move, alpha, np.inf)
        if value > alpha:
            best, alpha = move, value
    return best


def max_value(state, depth, alpha, beta):
    """Our turn: the best value over our three moves, stopping once it reaches beta."""
    if depth == 0 or not state[3].all():
        return evaluate(state)
    value = -np.inf
    for move in range(3):
        value = max(value, min_value(state, depth, move, alpha, beta))
        if value >= beta:
            return value          # the opponent already has a reply that keeps us below this
        alpha = max(alpha, value)
    return value


def min_value(state, depth, my_move, alpha, beta):
    """The opponent's turn, knowing our move: the worst value for us, stopping once it reaches alpha."""
    value = np.inf
    for opp_move in range(3):
        value = min(value, max_value(result(state, my_move, opp_move), depth - 1, alpha, beta))
        if value <= alpha:
            return value          # we already have a move worth at least this
        beta = min(beta, value)
    return value


def result(state, my_move, opp_move):
    """The state after both riders move (on copies, so the parent state stays as it was)."""
    board, heads, heading, alive = (a.copy() for a in state)
    step(board, heads, heading, alive, np.full(2, -1, dtype=np.int32), 0, [my_move, opp_move])
    return board, heads, heading, alive


def evaluate(state):
    """Win, loss or draw when someone died, otherwise our territory minus the opponent's."""
    board, heads, _, alive = state
    if not alive[0]:
        return 0 if not alive[1] else -WIN
    if not alive[1]:
        return WIN
    mine, theirs = nb_territory(board, heads, alive)
    return int(mine) - int(theirs)


def nearest_opponent(heads, alive, me, n):
    """The living opponent closest to us on the torus (Manhattan distance), or None."""
    best, best_dist = None, None
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
        dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
        dist = min(dr, n - dr) + min(dc, n - dc)
        if best_dist is None or dist < best_dist:
            best, best_dist = i, dist
    return best


def first_safe_move(board, heads, heading, me):
    """With no opponent left there is nothing to search: the first move that does not crash."""
    n = board.shape[0]
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
