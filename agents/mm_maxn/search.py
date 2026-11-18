"""agents/mm_table, with max-n instead of paranoid: each member of the team plays for itself, not against us.

In agents/mm_table the team chooses its joint move to make our value as low as possible (paranoid). It will crash
into a trail, or into the cell we move into, whenever that hurts us, so near an opponent's head the search fears a
head-on collision at every move and keeps away. Sturtevant's analysis of paranoid (Lecture 9, slide "Paranoid
Analysis") names this assumption: a player takes an arbitrarily large loss for an arbitrarily small penalty to us.

Max-n (Lecture 8, slides "Review" and "Maxn") gives every rider its own value and lets each one maximize it. Here a
rider's value is its own territory; dying is the worst it can do (-WIN, sooner is worse), being the last searched
rider alive the best (+WIN). In each round we choose first, then each living member in turn, each knowing the moves
chosen before it, as the team knows ours in agents/mm_table; then everyone moves at once. Ties go against us, the
player at the root (Lecture 9, slide "Opponent modeling").

Alpha-beta does not apply: its cut-offs need one value that one side raises and the other lowers. Max-n can prune
only when the players' values add up to a constant (Lecture 8, "Can we prune in maxn?" and "Shallow pruning"), and
territories do not: the riders outside the team claim cells too. So every node is searched and the search is
shallower; iterative deepening still keeps the last depth that finished.

The rest is agents/mm_table's: the two nearest opponents as the team, the other riders moving by the P(straight)
table, the fill once we are sealed off, the adaptive clock.
"""

import time

import numpy as np

from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all.search import MAX_DEPTH, OPPONENTS, WIN, OutOfTime
from agents.mm_table import clock
from agents.mm_table.opponents import TABLE, predicted_move, root_prev
from agents.mm_table.search import result
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated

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
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value[0]) >= WIN:
            break                 # a sure win or loss: searching deeper cannot change it
    clock.finished(stop)
    return best


def search(state, depth):
    """(our best move, the values it leads to) of a max-n search `depth` rounds deep."""
    moves = round_moves(state)
    best, value = 0, None
    for move in range(3):
        moves[0] = move
        v = turn(state, depth, moves, 1)
        if value is None or v[0] > value[0]:
            best, value = move, v
    return best, value


def values(state, depth):
    """The values of a round's start: every searched rider's, chosen by max-n over the rounds left."""
    alive, end = state[3], state[5]
    if depth == 0 or not alive[0] or not alive[1:end].any():
        return evaluate(state, depth)
    moves = round_moves(state)
    best = None
    for move in range(3):
        moves[0] = move
        v = turn(state, depth, moves, 1)
        if best is None or v[0] > best[0]:
            best = v
    return best


def round_moves(state):
    """A round's moves before anyone searched chooses: the riders outside the team play their most likely
    move, dead riders do not move."""
    board, heads, heading, alive, prev, end = state
    moves = np.zeros(len(alive), np.int64)
    for i in range(end, len(alive)):
        if alive[i]:
            moves[i] = predicted_move(board, heads, heading, prev, i, TABLE)
    return moves


def turn(state, depth, moves, k):
    """Searched rider k chooses, knowing the moves of riders 0 .. k-1: the values of its best move for itself,
    ties against us. Once every searched rider has chosen, everyone moves and the next round starts."""
    alive, end = state[3], state[5]
    if k == end:
        return values(result(state, moves), depth - 1)
    if not alive[k]:
        return turn(state, depth, moves, k + 1)
    best = None
    for move in range(3):
        moves[k] = move
        v = turn(state, depth, moves, k + 1)
        if best is None or v[k] > best[k] or (v[k] == best[k] and v[0] < best[0]):
            best = v
    moves[k] = 0
    return best


def evaluate(state, depth):
    """Every searched rider's value: -WIN - `depth` (rounds left) if dead, WIN + `depth` if the last searched
    rider alive, otherwise its territory (the cells it reaches first, every living rider claiming cells).
    All dead in the same round: 0 for all."""
    if time.perf_counter() > stop:
        raise OutOfTime
    board, heads, _, alive, _, end = state
    living = int(alive[:end].sum())
    if living == 0:
        return np.zeros(end, np.int64)
    counts = nb_territory(board, heads, alive)
    v = np.empty(end, np.int64)
    for i in range(end):
        v[i] = -WIN - depth if not alive[i] else WIN + depth if living == 1 else counts[i]
    return v
