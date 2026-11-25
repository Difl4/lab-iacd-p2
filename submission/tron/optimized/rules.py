"""Numba twin of `tron.standard.rules`."""

import numpy as np

from submission.tron.encoding import DC, DR, TURN
from submission.tron.optimized._jit import njit

_ALIVE = np.iinfo(np.int32).max


@njit
def nb_step(board, heads, heading, alive, death, turn, moves):
    n = board.shape[0]
    R = alive.shape[0]
    turn += 1
    tr = np.empty(R, np.int32)
    tc = np.empty(R, np.int32)
    th = np.empty(R, np.int32)
    for i in range(R):
        if not alive[i]:
            continue
        move = moves[i]
        if move < 0 or move > 2:
            move = 0
        h = (heading[i] + TURN[move]) % 4
        tr[i] = (heads[i, 0] + DR[h]) % n
        tc[i] = (heads[i, 1] + DC[h]) % n
        th[i] = h
    dies = np.zeros(R, np.bool_)
    for i in range(R):
        if not alive[i]:
            continue
        if board[tr[i], tc[i]] == 1:
            dies[i] = True
            continue
        for j in range(R):
            if j != i and alive[j] and tr[j] == tr[i] and tc[j] == tc[i]:
                dies[i] = True
                break
    for i in range(R):
        if not alive[i]:
            continue
        heads[i, 0] = tr[i]
        heads[i, 1] = tc[i]
        heading[i] = th[i]
        board[tr[i], tc[i]] = 1
        if dies[i]:
            alive[i] = False
            death[i] = turn
    return turn


@njit
def nb_step_undoable(board, heads, heading, alive, moves, undo):
    n = board.shape[0]
    R = alive.shape[0]
    tr = np.empty(R, np.int32)
    tc = np.empty(R, np.int32)
    th = np.empty(R, np.int32)
    for i in range(R):
        undo[i, 0] = heads[i, 0]
        undo[i, 1] = heads[i, 1]
        undo[i, 2] = heading[i]
        undo[i, 3] = alive[i]
        undo[i, 4] = -1
        undo[i, 5] = -1
        if not alive[i]:
            continue
        move = moves[i]
        if move < 0 or move > 2:
            move = 0
        h = (heading[i] + TURN[move]) % 4
        tr[i] = (heads[i, 0] + DR[h]) % n
        tc[i] = (heads[i, 1] + DC[h]) % n
        th[i] = h
    dies = np.zeros(R, np.bool_)
    for i in range(R):
        if not alive[i]:
            continue
        if board[tr[i], tc[i]] == 1:
            dies[i] = True
            continue
        for j in range(R):
            if j != i and alive[j] and tr[j] == tr[i] and tc[j] == tc[i]:
                dies[i] = True
                break
    for i in range(R):
        if not alive[i]:
            continue
        heads[i, 0] = tr[i]
        heads[i, 1] = tc[i]
        heading[i] = th[i]
        if board[tr[i], tc[i]] == 0:
            board[tr[i], tc[i]] = 1
            undo[i, 4] = tr[i]
            undo[i, 5] = tc[i]
        if dies[i]:
            alive[i] = False


@njit
def nb_undo_step(board, heads, heading, alive, undo):
    for i in range(alive.shape[0]):
        if undo[i, 4] >= 0:
            board[undo[i, 4], undo[i, 5]] = 0
        heads[i, 0] = undo[i, 0]
        heads[i, 1] = undo[i, 1]
        heading[i] = undo[i, 2]
        alive[i] = undo[i, 3] != 0


@njit
def nb_over(alive, turn, max_turns):
    return alive.sum() <= 1 or turn >= max_turns


@njit
def nb_ranks(alive, death):
    R = alive.shape[0]
    survival = np.empty(R, np.int64)
    for i in range(R):
        survival[i] = _ALIVE if alive[i] else death[i]
    result = np.empty(R, np.float64)
    for i in range(R):
        better = 0
        tied = 0
        for j in range(R):
            if survival[j] > survival[i]:
                better += 1
            elif survival[j] == survival[i]:
                tied += 1
        result[i] = better + (tied + 1) / 2
    return result
