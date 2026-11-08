"""Many games at once: the per-game kernels run in parallel over the game axis.

Arrays are the per-game arrays of `tron.encoding` with a leading game axis B. `count[b]` riders play
in game b; slots from `count[b]` on are padding, always dead, never ranked. `done[b]` marks a finished
game, which no call touches until the caller resets it.
"""

import numpy as np

from tron.optimized._jit import njit, prange
from tron.optimized.features import (CHANNELS, OPPONENT_HEADS, OPPONENT_NEXT, TRAILS,  # noqa: F401
                                     nb_move_features, nb_rider_window)
from tron.optimized.rules import nb_over, nb_ranks, nb_step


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


@njit(parallel=True)
def nb_batch_windows(board, heads, heading, alive, done, out):
    """out[b, i] = rider i's rotated window: trails, opponent heads, cells opponents can enter next."""
    for b in prange(board.shape[0]):
        if done[b]:
            continue
        for i in range(alive.shape[1]):
            if alive[b, i]:
                nb_rider_window(board[b], heads[b], heading[b], alive[b], i, out[b, i])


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
