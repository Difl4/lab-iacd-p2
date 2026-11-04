"""Numba twin of standard.py: same arguments, same move. Optional — delete this file until the
standard version is worth speeding up. Build on tron.optimized.features (nb_space, nb_territory, ...).
"""

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit


@njit
def nb_policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
