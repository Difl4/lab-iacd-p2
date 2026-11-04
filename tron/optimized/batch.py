"""Many games at once: the per-game kernels run in parallel over the game axis.

Arrays are the per-game arrays of `tron.encoding` with a leading game axis B. `count[b]` riders play
in game b; slots from `count[b]` on are padding, always dead, never ranked. `done[b]` marks a finished
game, which no call touches until the caller resets it.
"""

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit, prange
from tron.optimized.features import nb_move_features, nb_window_into
from tron.optimized.rules import nb_over, nb_ranks, nb_step

#: window channels
TRAILS, OPPONENT_HEADS, OPPONENT_NEXT = 0, 1, 2
CHANNELS = 3


@njit(parallel=True)
def nb_batch_step(board, heads, heading, alive, death, turn, done, max_turns, moves):
    for b in prange(board.shape[0]):
        if done[b]:
            continue
        turn[b] = nb_step(board[b], heads[b], heading[b], alive[b], death[b], turn[b], moves[b])
        done[b] = nb_over(alive[b], turn[b], max_turns)


@njit(parallel=True)
def nb_batch_policy(nb_policy, controlled, board, heads, heading, alive, done, u, moves):
    """moves[b, i] = `nb_policy`'s move for every living rider with controlled[b, i].

    `nb_policy` is any agent's compiled policy (agents/<name>/optimized.py); Numba compiles this loop
    once per policy passed."""
    for b in prange(board.shape[0]):
        if done[b]:
            continue
        for i in range(alive.shape[1]):
            if alive[b, i] and controlled[b, i]:
                moves[b, i] = nb_policy(board[b], heads[b], heading[b], alive[b], i, u[b, i])


@njit
def _to_window(n, k, r0, c0, h0, r, c):
    """Window coordinates (i, j) of board cell (r, c) for a head at (r0, c0) facing h0, or (-1, -1)."""
    dr = (r - r0) % n
    dc = (c - c0) % n
    if dr > n // 2:
        dr -= n
    if dc > n // 2:
        dc -= n
    right = (h0 + 1) % 4
    f = dr * DR[h0] + dc * DC[h0]          # projection on the heading
    s = dr * DR[right] + dc * DC[right]    # projection on the right-hand side
    half = k // 2
    i = half - f
    j = half + s
    if 0 <= i < k and 0 <= j < k:
        return i, j
    return -1, -1


@njit(parallel=True)
def nb_batch_windows(board, heads, heading, alive, done, out):
    """out[b, i] = rider i's rotated window: trails, opponent heads, cells opponents can enter next."""
    n = board.shape[1]
    k = out.shape[3]
    for b in prange(board.shape[0]):
        if done[b]:
            continue
        for i in range(alive.shape[1]):
            if not alive[b, i]:
                continue
            r0, c0, h0 = heads[b, i, 0], heads[b, i, 1], heading[b, i]
            nb_window_into(board[b], r0, c0, h0, out[b, i, TRAILS])
            out[b, i, OPPONENT_HEADS] = 0
            out[b, i, OPPONENT_NEXT] = 0
            for j in range(alive.shape[1]):
                if j == i or not alive[b, j]:
                    continue
                wi, wj = _to_window(n, k, r0, c0, h0, heads[b, j, 0], heads[b, j, 1])
                if wi >= 0:
                    out[b, i, OPPONENT_HEADS, wi, wj] = 1
                for move in range(3):
                    h = (heading[b, j] + TURN[move]) % 4
                    r = (heads[b, j, 0] + DR[h]) % n
                    c = (heads[b, j, 1] + DC[h]) % n
                    if board[b, r, c] == 0:
                        wi, wj = _to_window(n, k, r0, c0, h0, r, c)
                        if wi >= 0:
                            out[b, i, OPPONENT_NEXT, wi, wj] = 1


@njit(parallel=True)
def nb_batch_move_features(board, heads, heading, alive, done, out):
    for b in prange(board.shape[0]):
        if done[b]:
            continue
        for i in range(alive.shape[1]):
            if alive[b, i]:
                out[b, i] = nb_move_features(board[b], heads[b], heading[b], alive[b], i)


@njit(parallel=True)
def nb_batch_ranks(alive, death, count, out):
    """out[b, :count[b]] = final ranks; padding slots get 0."""
    for b in prange(alive.shape[0]):
        out[b] = 0
        c = count[b]
        out[b, :c] = nb_ranks(alive[b, :c], death[b, :c])
