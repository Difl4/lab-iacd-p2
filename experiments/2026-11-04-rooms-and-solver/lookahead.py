"""The fill heuristic of fill.py with a look-ahead: each move is judged by the best colour bound reachable
after `depth` of our own moves, so walking into a doorway that will split the region a few moves later
is seen before it is taken. Ties: as fill.py (hug the wall)."""

import numpy as np

from harvest import N, STEPS, colour_bound, region_of


def bound_after(board, r, c):
    rest = region_of(board, r, c)
    cells = list(zip(*np.nonzero(rest)))
    return colour_bound(cells, (r, c))[2] if cells else 0


def best_ahead(board, r, c, depth):
    """Most cells provably reachable from (r, c) after up to `depth` more moves: moves made + bound left."""
    if depth == 0:
        return bound_after(board, r, c)
    best = -1
    for dr, dc in STEPS:
        nr, nc = (r + dr) % N, (c + dc) % N
        if board[nr, nc]:
            continue
        board[nr, nc] = 1
        best = max(best, 1 + best_ahead(board, nr, nc, depth - 1))
        board[nr, nc] = 0
    return best if best >= 0 else 0


def fill_lookahead(board, head, depth=4):
    board = board.copy()
    r, c = head
    path = []
    while True:
        options = []
        for dr, dc in STEPS:
            nr, nc = (r + dr) % N, (c + dc) % N
            if board[nr, nc]:
                continue
            board[nr, nc] = 1
            value = best_ahead(board, nr, nc, depth - 1)
            onward = sum(board[(nr + a) % N, (nc + b) % N] == 0 for a, b in STEPS)
            board[nr, nc] = 0
            options.append((value, -onward, nr, nc))
        if not options:
            return path
        _, _, r, c = max(options)
        board[r, c] = 1
        path.append((int(r), int(c)))
