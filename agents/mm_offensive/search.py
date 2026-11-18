"""agents/mm_maxn, with the directed offensive strategy: on our turns we pick what is worst for a target opponent.

Zuckerman, Felner & Kraus (IJCAI 2009, §2) call it the Directed Offensive strategy, the offensive counterpart of
paranoid. The root player first chooses a target opponent; then, on its own levels of the tree, it picks the child
with the lowest value for the target, while every opponent maximizes its own value, as in max-n. Paranoid is the
reverse: we guard our value and the opponents attack it.

The target is the leader, as in the paper's MP-Mix (§3, Algorithm 1): the member of the team with the most territory
at the root. Unlike MP-Mix, we always attack (there are no thresholds, and we never switch to max-n or paranoid). The
paper found this alone was its worst player in Hearts (§4.1, Experiment 3), which is what we want to test in Tron.

Our own value is not in the choice. Between moves equally bad for the target we take the one best for us: a tie
rule the paper does not give, so ours.

The rest is agents/mm_maxn's: the opponents' max-n with ties against us, values from territory, the other riders by
the P(straight) table, no alpha-beta, iterative deepening, the fill once we are sealed off, the adaptive clock.
"""

import numpy as np

from agents.mm_maxn import search as maxn
from agents.mm_maxn.search import evaluate, round_moves
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all.search import MAX_DEPTH, OPPONENTS, WIN, OutOfTime
from agents.mm_table import clock
from agents.mm_table.opponents import root_prev
from agents.mm_table.search import result
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))     # sealed off: fill, no search
    maxn.stop = clock.deadline()                       # mm_maxn's evaluate checks it
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, board.shape[0], OPPONENTS)
    if not team:
        return best
    others = [i for i in range(len(alive)) if alive[i] and i != me and i not in team]
    riders = [me, *team, *others]                     # rider 0 is us, 1 .. len(team) the team, then the rest
    prev = root_prev(board, heads, heading, me)[riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), prev, 1 + len(team))
    target = leader(state)
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth, target)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value[target]) >= WIN:
            break                 # the target surely dies or wins: searching deeper cannot change it
    clock.finished(maxn.stop)
    return best


def leader(state):
    """The member of the team with the most territory now (the first on a tie)."""
    board, heads, _, alive, _, end = state
    counts = nb_territory(board, heads, alive)
    return 1 + int(np.argmax(counts[1:end]))


def better(v, best, target):
    """Is v a better choice for us than best: lower for the target, or as low and higher for us?"""
    return best is None or v[target] < best[target] or (v[target] == best[target] and v[0] > best[0])


def search(state, depth, target):
    """(our move, the values it leads to) of a max-n search `depth` rounds deep, our levels attacking `target`."""
    moves = round_moves(state)
    best, value = 0, None
    for move in range(3):
        moves[0] = move
        v = turn(state, depth, moves, 1, target)
        if better(v, value, target):
            best, value = move, v
    return best, value


def values(state, depth, target):
    """The values of a round's start: we pick the move worst for the target, the team plays max-n."""
    alive, end = state[3], state[5]
    if depth == 0 or not alive[0] or not alive[1:end].any():
        return evaluate(state, depth)
    moves = round_moves(state)
    best = None
    for move in range(3):
        moves[0] = move
        v = turn(state, depth, moves, 1, target)
        if better(v, best, target):
            best = v
    return best


def turn(state, depth, moves, k, target):
    """As in agents/mm_maxn: searched rider k picks its best move for itself, ties against us; once all have
    chosen, everyone moves and the next round starts."""
    alive, end = state[3], state[5]
    if k == end:
        return values(result(state, moves), depth - 1, target)
    if not alive[k]:
        return turn(state, depth, moves, k + 1, target)
    best = None
    for move in range(3):
        moves[k] = move
        v = turn(state, depth, moves, k + 1, target)
        if best is None or v[k] > best[k] or (v[k] == best[k] and v[0] < best[0]):
            best = v
    moves[k] = 0
    return best
