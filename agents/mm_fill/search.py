"""agents/mm_paranoid_all, with the endgame fill once nobody else can reach our region.

When no living opponent's head touches our region, nothing the others do changes how long we live: the
game for us is the longest path through our own cells. The minimax search does not see that game. Its
value is territory, which only counts the cells, so it walks into a dead end or splits the region as
readily as it fills it, and it spends its 0.75 s every move on a decision a solver makes better in about
a millisecond. Here, once we are isolated (tron.optimized.fill.nb_isolated), the move is
nb_fill_move's: the one that keeps the most usable cells two moves ahead (colour bound and room-tree
bound, see experiments/2026-11-04-rooms-and-solver). It is the fill agents/mcts plays.

Until we are isolated this plays as agents/mm_paranoid_all.
"""

from agents.mm_paranoid_all.search import policy as search_policy
from tron.optimized.fill import nb_fill_move, nb_isolated


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))     # sealed off: fill, no search
    return search_policy(board, heads, heading, alive, me, u)
