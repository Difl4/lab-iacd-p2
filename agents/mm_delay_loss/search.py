"""agents/mm_iterative, but a loss is less bad the later it comes, and a win better the sooner.

Before, every loss was worth -WIN: when all moves lose the first one (forward) was played, even if it
crashes at once and another move survives for rounds. As the search is pessimistic (the opponent
knows our move) such a "sure" loss is often not real, so holding on longest gives the opponent time
to go wrong. Now a loss is worth -WIN minus the rounds that were still left to search, and a win
WIN plus them. Everything else is a copy of agents/mm_iterative/search.py (agents never import each
other).

The depth reached depends on the machine, so the move can too. Ties go to the first move in
forward, left, right order; `u` is unused.
"""

import time

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.standard.rules import step

from tron.optimized.features import nb_territory

TIME_LIMIT = 0.75  # seconds per move; the tournament allows 1 s
MAX_DEPTH = 64     # rounds; only reached when every line ends quickly
WIN = 10 ** 6      # value of a won position, above any territory difference

deadline = 0.0     # set by policy at the start of every move, checked before every evaluation


class OutOfTime(Exception):
    pass


def policy(board, heads, heading, alive, me, u):
    global deadline
    deadline = time.perf_counter() + TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    opp = nearest_opponent(heads, alive, me, n)
    if opp is None:
        return best
    pair = [me, opp]
    state = (board, heads[pair], heading[pair], np.ones(2, dtype=np.bool_))   # rider 0 us, 1 them
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value) >= WIN:
            break                 # a sure win or loss: searching deeper cannot change it
    return best


def search(state, depth):
    """(best move, its value) of an alpha-beta search `depth` rounds deep."""
    best, alpha = 0, -np.inf
    for move in range(3):
        value = min_value(state, depth, move, alpha, np.inf)
        if value > alpha:
            best, alpha = move, value
    return best, alpha


def max_value(state, depth, alpha, beta):
    """Our turn: the best value over our three moves, stopping once it reaches beta."""
    if depth == 0 or not state[3].all():
        return evaluate(state, depth)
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


def evaluate(state, depth):
    """Win or loss (sooner is bigger, `depth` = rounds left) or draw, otherwise our territory minus theirs."""
    if time.perf_counter() > deadline:
        raise OutOfTime
    board, heads, _, alive = state
    if not alive[0]:
        return 0 if not alive[1] else -WIN - depth
    if not alive[1]:
        return WIN + depth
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
    """The first move that does not crash: played with no opponent left, or if depth 1 runs out of time."""
    n = board.shape[0]
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
