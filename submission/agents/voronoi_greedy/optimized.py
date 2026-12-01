"""Numba twin of agents/voronoi_greedy/standard.py."""

from submission.tron.encoding import DC, DR, TURN
from submission.tron.optimized._jit import njit
from submission.tron.optimized.features import nb_next_cells, nb_territory
from submission.tron.optimized.fill import nb_fill_move, nb_isolated


@njit
def nb_policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return nb_fill_move(board, heads, heading, me)
    n = board.shape[0]
    contested = nb_next_cells(board, heads, heading, alive, me)
    r0, c0 = heads[me, 0], heads[me, 1]
    best, best_free, best_room = 0, -1, -1
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r = (r0 + DR[h]) % n
        c = (c0 + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        heads[me, 0], heads[me, 1] = r, c
        room = nb_territory(board, heads, alive)[me]
        heads[me, 0], heads[me, 1] = r0, c0
        board[r, c] = 0
        free = 1 - contested[r, c]
        if free > best_free or (free == best_free and room > best_room):
            best, best_free, best_room = move, free, room
    return best
