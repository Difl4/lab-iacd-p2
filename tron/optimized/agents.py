"""Numba twin of `tron.standard.agents`."""

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit
from tron.optimized.features import nb_next_cells, nb_space


@njit
def nb_safe_random(board, heads, heading, alive, me, u):
    n = board.shape[0]
    safe = [0] * 0
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            safe.append(move)
    if len(safe) == 0:
        return 0
    return safe[int(u * len(safe))]


@njit
def nb_greedy_space(board, heads, heading, alive, me, u):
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


#: policy ids used by the batched step (env opponents); POLICY_NAMES[i] is the standard name
POLICY_NAMES = ("safe_random", "greedy_space")
SAFE_RANDOM, GREEDY_SPACE = 0, 1


@njit
def nb_policy(policy, board, heads, heading, alive, me, u):
    """Dispatch by policy id, so compiled batched code can run any baseline."""
    if policy == GREEDY_SPACE:
        return nb_greedy_space(board, heads, heading, alive, me, u)
    return nb_safe_random(board, heads, heading, alive, me, u)
