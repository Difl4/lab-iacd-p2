"""agents/mm_paranoid, with every living rider's head in the territory, not only ours and the team's.

agents/mm_paranoid measures territory (who reaches each free cell first) from three heads: ours and
the two of the team. The other riders are trail only, so a region one of them reaches first counts as
ours, and the search walks into room it will lose. Here those riders still stand still and stay out of
the search, but their heads are sources of the territory as well: a cell they reach first belongs to
nobody we count. The value is still our territory minus the team's.

The search is agents/mm_paranoid's; only the state grows a fifth entry, the heads of the riders outside
the team, which never move. With no rider outside the team this plays as agents/mm_paranoid.
"""

import itertools
import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from tron.optimized.features import nb_territory
from tron.optimized.rules import nb_step

OPPONENTS = 2      # size of the team searched against: the nearest living opponents
TIME_LIMIT = 0.75  # seconds per move; the tournament allows 1 s
MAX_DEPTH = 64     # rounds; only reached when every line ends quickly
WIN = 10 ** 6      # value of a won position, above any territory difference

deadline = 0.0     # set by policy at the start of every move, checked before every evaluation


class OutOfTime(Exception):
    pass


nb_step(np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.int32), np.zeros(2, np.int8), np.ones(2, np.bool_),
        np.empty(2, np.int32), 0, np.zeros(2, np.int64))          # compile now, not inside play()


def policy(board, heads, heading, alive, me, u):
    global deadline
    deadline = time.perf_counter() + TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, OPPONENTS)
    if not team:
        return best
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_),   # rider 0 us
             heads[others])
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
    alive = state[3]
    if depth == 0 or not alive[0] or not alive[1:].any():
        return evaluate(state, depth)
    value = -np.inf
    for move in range(3):
        value = max(value, min_value(state, depth, move, alpha, beta))
        if value >= beta:
            return value          # the team already has a reply that keeps us below this
        alpha = max(alpha, value)
    return value


def min_value(state, depth, my_move, alpha, beta):
    """The team's turn, knowing our move: the worst value for us over the joint moves of its living members."""
    members = [i for i in range(1, len(state[3])) if state[3][i]]
    value = np.inf
    for team_moves in itertools.product(range(3), repeat=len(members)):
        moves = [my_move] + [0] * (len(state[3]) - 1)      # dead riders do not move
        for i, move in zip(members, team_moves):
            moves[i] = move
        value = min(value, max_value(result(state, moves), depth - 1, alpha, beta))
        if value <= alpha:
            return value          # we already have a move worth at least this
        beta = min(beta, value)
    return value


def result(state, moves):
    """The state after we and the team move (on copies, so the parent state stays as it was)."""
    board, heads, heading, alive = (a.copy() for a in state[:4])
    nb_step(board, heads, heading, alive, np.empty(len(alive), np.int32), 0, np.asarray(moves, np.int64))
    return board, heads, heading, alive, state[4]


def evaluate(state, depth):
    """Win or loss (sooner is bigger, `depth` = rounds left) or draw, otherwise our territory minus the
    team's, with the riders outside the team claiming the cells they reach first."""
    if time.perf_counter() > deadline:
        raise OutOfTime
    board, heads, _, alive, others = state
    if not alive[0]:
        return 0 if not alive[1:].any() else -WIN - depth
    if not alive[1:].any():
        return WIN + depth
    counts = nb_territory(board, np.concatenate((heads, others)),
                          np.concatenate((alive, np.ones(len(others), dtype=np.bool_))))
    return int(counts[0]) - int(counts[1:len(alive)].sum())
