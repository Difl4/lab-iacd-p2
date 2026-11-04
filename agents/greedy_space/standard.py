"""The move into the most reachable space, avoiding cells an opponent can also enter next turn.

The spec's sanity-check baseline: a flood-fill score, blind to what opponents do beyond the head-on
danger. Ties go to the first move in forward, left, right order; `u` is unused.
"""

from tron.encoding import DC, DR, TURN
from tron.standard.features import next_cells, space


def policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    contested = next_cells(board, heads, heading, alive, me)
    best, best_score = 0, (-1, -1)
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        room = space(board, r, c)
        board[r, c] = 0
        score = (1 - int(contested[r, c]), room)
        if score > best_score:
            best, best_score = move, score
    return best
