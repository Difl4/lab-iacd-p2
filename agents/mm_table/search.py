"""agents/mm_ordering, with the riders outside the team moving instead of standing still.

In agents/mm_ordering the two nearest opponents are the team: the search tries all their joint moves. The other
riders stand still for the whole search: their heads claim cells in the territory, but never advance. Here they
move every round, by their most likely move under the P(straight) table (opponents.py). They do not branch,
so the search costs about as much as before. The value is still our territory minus the team's, and a win
still needs the team dead.

The time per move is no longer a fixed 0.75 s but adapts to the machine (clock.py): 1 s minus a 50 ms reserve
and twice the worst lateness seen.
"""

import itertools
import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all.search import MAX_DEPTH, OPPONENTS, WIN, OutOfTime
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step

from . import clock
from .opponents import TABLE, predicted_move, root_prev

best_moves = {}    # path from the root -> index of the best move found there, for the current move of the game
stop = 0.0         # this move's deadline (time.perf_counter()), checked before every evaluation


def policy(board, heads, heading, alive, me, u):
    global stop
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))     # sealed off: fill, no search
    stop = clock.deadline()
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, board.shape[0], OPPONENTS)
    if not team:
        return best
    others = [i for i in range(len(alive)) if alive[i] and i != me and i not in team]
    riders = [me, *team, *others]                     # rider 0 is us, 1 .. len(team) the team, then the rest
    prev = root_prev(board, heads, heading, me)[riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), prev, 1 + len(team))
    best_moves.clear()
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value) >= WIN:
            break                 # a sure win or loss: searching deeper cannot change it
    clock.finished(stop)
    return best


def search(state, depth):
    """(best move, its value) of an alpha-beta search `depth` rounds deep, best_moves' guesses first."""
    value = max_value(state, depth, -np.inf, np.inf, ())
    return best_moves[()], value


def first(count, path):
    """The indices 0 .. count-1, the one remembered at `path` first."""
    guess = best_moves.get(path)
    return range(count) if guess is None else [guess] + [i for i in range(count) if i != guess]


def max_value(state, depth, alpha, beta, path):
    """Our turn: the best value over our three moves, stopping once it reaches beta."""
    alive, end = state[3], state[5]
    if depth == 0 or not alive[0] or not alive[1:end].any():
        return evaluate(state, depth)
    value, best = -np.inf, None
    for move in first(3, path):
        v = min_value(state, depth, move, alpha, beta, path + (move,))
        if v > value:
            value, best = v, move
        if value >= beta:
            break                 # the team already has a reply that keeps us below this
        alpha = max(alpha, value)
    best_moves[path] = best
    return value


def min_value(state, depth, my_move, alpha, beta, path):
    """The team's turn, knowing our move: the worst value for us over the joint moves of its living members.
    The riders outside the team play their most likely move in every branch."""
    board, heads, heading, alive, prev, end = state
    members = [i for i in range(1, end) if alive[i]]
    moves = np.zeros(len(alive), np.int64)            # dead riders do not move
    moves[0] = my_move
    for i in range(end, len(alive)):
        if alive[i]:
            moves[i] = predicted_move(board, heads, heading, prev, i, TABLE)
    joint = list(itertools.product(range(3), repeat=len(members)))
    value, best = np.inf, None
    for k in first(len(joint), path):
        moves[members] = joint[k]
        v = max_value(result(state, moves), depth - 1, alpha, beta, path + (k,))
        if v < value:
            value, best = v, k
        if value <= alpha:
            break                 # we already have a move worth at least this
        beta = min(beta, value)
    best_moves[path] = best
    return value


def result(state, moves):
    """The state after everyone moves (on copies, so the parent state stays as it was)."""
    board, heads, heading, alive, prev, end = state
    board, heads, heading, new_alive = board.copy(), heads.copy(), heading.copy(), alive.copy()
    nb_step(board, heads, heading, new_alive, np.empty(len(alive), np.int32), 0, moves)
    prev = np.where(alive, moves != 0, prev)          # the move each rider just made becomes its previous one
    return board, heads, heading, new_alive, prev, end


def evaluate(state, depth):
    """Win or loss (sooner is bigger, `depth` = rounds left) or draw, otherwise our territory minus the
    team's, every living rider claiming the cells it reaches first."""
    if time.perf_counter() > stop:
        raise OutOfTime
    board, heads, _, alive, _, end = state
    if not alive[0]:
        return 0 if not alive[1:end].any() else -WIN - depth
    if not alive[1:end].any():
        return WIN + depth
    counts = nb_territory(board, heads, alive)
    return int(counts[0]) - int(counts[1:end].sum())
