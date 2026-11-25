"""The rules on per-game arrays (see `tron.encoding`), equal to `tron.engine.TronGame.step`."""

import numpy as np

from submission.tron.encoding import DC, DR, TURN


def step(board, heads, heading, alive, death, turn, moves):
    """Play one simultaneous turn in place and return the new turn number.

    `moves[i]` is 0 forward, 1 left or 2 right for rider i; anything else plays forward, as the
    tournament does. Dead riders do not move.
    """
    n = board.shape[0]
    turn += 1
    movers = [i for i in range(len(alive)) if alive[i]]
    targets = {}
    for i in movers:
        move = moves[i] if 0 <= moves[i] <= 2 else 0
        h = (heading[i] + TURN[move]) % 4
        targets[i] = ((heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n, h)
    claims = {}
    for r, c, _ in targets.values():
        claims[(r, c)] = claims.get((r, c), 0) + 1
    for i, (r, c, h) in targets.items():
        if board[r, c] == 1 or claims[(r, c)] > 1:   # a trail, or a cell another rider takes now
            alive[i] = False
            death[i] = turn
        heads[i] = (r, c)
        heading[i] = h
    for r, c, _ in targets.values():                  # fatal cells become trails too
        board[r, c] = 1
    return turn


#: columns of the record `step_undoable` writes for each rider, which `undo_step` reads back
UNDO_COLUMNS = 6     # row, column, heading and alive before the turn; the cell this rider's move set (-1, -1 if none)


def step_undoable(board, heads, heading, alive, moves, undo):
    """`step` in place for a search: the same new state (no death or turn), and `undo` (R, UNDO_COLUMNS) int32
    records what `undo_step` needs to put the state back, so a search can walk its tree on one board instead of
    copying it at every node.

    A rider's cell is recorded only when its move turned a free cell into a trail: a crash into a trail leaves the
    board as it was, and of two riders entering the same free cell only the first records it.
    """
    n = board.shape[0]
    for i in range(len(alive)):
        undo[i, 0], undo[i, 1], undo[i, 2], undo[i, 3] = heads[i, 0], heads[i, 1], heading[i], alive[i]
        undo[i, 4] = undo[i, 5] = -1
    movers = [i for i in range(len(alive)) if alive[i]]
    targets = {}
    for i in movers:
        move = moves[i] if 0 <= moves[i] <= 2 else 0
        h = (heading[i] + TURN[move]) % 4
        targets[i] = ((heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n, h)
    claims = {}
    for r, c, _ in targets.values():
        claims[(r, c)] = claims.get((r, c), 0) + 1
    for i, (r, c, h) in targets.items():
        if board[r, c] == 1 or claims[(r, c)] > 1:
            alive[i] = False
        heads[i] = (r, c)
        heading[i] = h
    for i, (r, c, _) in targets.items():
        if board[r, c] == 0:
            board[r, c] = 1
            undo[i, 4], undo[i, 5] = r, c


def undo_step(board, heads, heading, alive, undo):
    """Put back the state `step_undoable` changed, from the `undo` record it wrote."""
    for i in range(len(alive)):
        if undo[i, 4] >= 0:
            board[undo[i, 4], undo[i, 5]] = 0
        heads[i, 0], heads[i, 1], heading[i], alive[i] = undo[i, 0], undo[i, 1], undo[i, 2], undo[i, 3]


def over(alive, turn, max_turns):
    return int(alive.sum()) <= 1 or turn >= max_turns


def ranks(alive, death):
    """Final rank of every rider: a later death ranks higher, ties share the mean of their ranks."""
    survival = np.where(alive, np.iinfo(np.int32).max, death)
    result = np.empty(len(alive), dtype=np.float64)
    for i in range(len(alive)):
        better = int((survival > survival[i]).sum())
        tied = int((survival == survival[i]).sum())
        result[i] = better + (tied + 1) / 2
    return result
