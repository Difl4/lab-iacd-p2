"""A rider whose trail wanders: forward most of the time, a random turn now and then, never into a trail
when a free move exists. Mixed with greedy_space it leaves irregular, trail-shaped regions (the walls are
riders' trails, the head is at the end of its own trail)."""

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit

TURN_CHANCE = 0.12


@njit
def nb_policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    if u < TURN_CHANCE:
        order = (1, 2, 0) if u < TURN_CHANCE / 2 else (2, 1, 0)     # try a turn first
    else:
        order = (0, 1, 2) if u < (1 + TURN_CHANCE) / 2 else (0, 2, 1)
    for move in order:
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
