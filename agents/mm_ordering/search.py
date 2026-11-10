"""agents/mm_fill, with every node's moves tried best first: first the move the previous depth found best there.

Iterative deepening searches the same tree again, one round deeper each time. Alpha-beta prunes most when the best
move of a node comes first, and the previous depth's best move is the best guess for it. So every node remembers
the move that was best (or cut the search) in `best_moves`, and the next depth tries that move first: ours at our
nodes, the team's joint move at the team's nodes. The value of the search does not change, only the work.

A node is named by the moves that lead to it from the root: the same path is the same position, as the search
always starts from the same root and plays the same rounds. Positions reached by different paths are not shared:
in Tron a trail records the path, so two paths almost never meet in one position (a transposition table would
almost never hit). The table is cleared at every move of the game, as the root changes.

Once we are isolated, the endgame fill plays, as in agents/mm_fill.
"""

import itertools
import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.optimized.fill import nb_fill_move, nb_isolated

best_moves = {}    # path from the root -> index of the best move found there, for the current move of the game


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))     # sealed off: fill, no search
    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, base.OPPONENTS)
    if not team:
        return best
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_), heads[others])
    best_moves.clear()
    for depth in range(1, base.MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except base.OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value) >= base.WIN:
            break                 # a sure win or loss: searching deeper cannot change it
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
    alive = state[3]
    if depth == 0 or not alive[0] or not alive[1:].any():
        return base.evaluate(state, depth)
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
    """The team's turn, knowing our move: the worst value for us over the joint moves of its living members."""
    members = [i for i in range(1, len(state[3])) if state[3][i]]
    joint = list(itertools.product(range(3), repeat=len(members)))
    value, best = np.inf, None
    for k in first(len(joint), path):
        moves = [my_move] + [0] * (len(state[3]) - 1)      # dead riders do not move
        for i, move in zip(members, joint[k]):
            moves[i] = move
        v = max_value(base.result(state, moves), depth - 1, alpha, beta, path + (k,))
        if v < value:
            value, best = v, k
        if value <= alpha:
            break                 # we already have a move worth at least this
        beta = min(beta, value)
    best_moves[path] = best
    return value
