"""The move that leaves us the most territory: the classic one-move Voronoi bot of Tron contests.

For each move that does not enter a trail, our head moves there (the others stand still) and we count our
territory: the free cells we reach strictly before every other living rider (tron.standard.features.territory).
The move with the most wins; a cell an opponent can also enter next turn comes last, as in greedy_space.
Once nobody can reach our region, the shared fill (tron.standard.fill) plays instead.

Such a bot walls itself off from its neighbours and seals large regions early, which is what the other teams
did in the first weekly run; it is a sparring partner for agents/mcts, not a contender. `u` is unused; ties go
to the first move in forward, left, right order.
"""

from tron.encoding import DC, DR, TURN
from tron.standard.features import next_cells, territory
from tron.standard.fill import fill_move, isolated


def policy(board, heads, heading, alive, me, u):
    if isolated(board, heads, alive, me):
        return fill_move(board, heads, heading, me)
    n = board.shape[0]
    contested = next_cells(board, heads, heading, alive, me)
    here = (int(heads[me, 0]), int(heads[me, 1]))
    best, best_score = 0, (-1, -1)
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r, c = (here[0] + DR[h]) % n, (here[1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1                              # step there, on the board and the heads, then put both back
        heads[me] = (r, c)
        score = (1 - int(contested[r, c]), int(territory(board, heads, alive)[me]))
        heads[me] = here
        board[r, c] = 0
        if score > best_score:
            best, best_score = move, score
    return best
