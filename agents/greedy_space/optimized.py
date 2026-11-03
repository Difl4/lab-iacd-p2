"""Numba twin of agents/greedy_space/standard.py."""

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit
from tron.optimized.features import nb_next_cells, nb_space


@njit
def nb_policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    contested = nb_next_cells(board, heads, heading, alive, me)
    best, best_free, best_room = 0, -1, -1
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r = (heads[me, 0] + DR[h]) % n
        c = (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        room = nb_space(board, r, c)
        board[r, c] = 0
        free = 1 - contested[r, c]
        if free > best_free or (free == best_free and room > best_room):
            best, best_free, best_room = move, free, room
    return best
