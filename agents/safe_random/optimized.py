"""Numba twin of agents/safe_random/standard.py."""

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit


@njit
def nb_policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    safe = [0] * 0
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            safe.append(move)
    if len(safe) == 0:
        return 0
    return safe[int(u * len(safe))]
