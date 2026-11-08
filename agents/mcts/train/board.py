"""The whole board as one rider sees it, rebuilt from a stored game (agents/mcts/train/generate.py).

A game file keeps every rider's move each turn, so replaying from the seed rebuilds every board. On the
torus a window as wide as the board holds every cell exactly once, with the rider's head at the centre
facing up: nb_rider_window with k = n is the whole board in the window's own frame and channels. Pooled
into blocks (coarse_maps), it is small enough to keep one per sample.
"""

import numpy as np

from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.features import CHANNELS, nb_rider_window
from tron.optimized.rules import nb_step


def replay(seed, moves, size, obstacles=None):
    """(turn, board, heads, heading, alive) before every turn of the game `seed` that played `moves` (T, R),
    on the cells it started with filled (`obstacles`, as generate.py stores them; None: the empty board).
    The arrays are reused: read them before taking the next item."""
    board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=size, seed=seed))
    if obstacles is not None:
        board |= obstacles.astype(board.dtype)
    turn = 0
    for row in moves:
        yield turn, board, heads, heading, alive
        turn = nb_step(board, heads, heading, alive, death, turn, row.astype(np.int32))


def whole_board(board, heads, heading, alive, i):
    """(CHANNELS, n, n): rider i's window as wide as the board."""
    n = board.shape[0]
    out = np.zeros((CHANNELS, n, n), np.uint8)
    nb_rider_window(board, heads, heading, alive, i, out)
    return out


def coarse_maps(seed, game, size, cells=32):
    """(N, CHANNELS, cells, cells) uint8 for the N samples of a stored game: each sample rider's whole-board
    view, each block holding how many of its (size / cells)² cells are set."""
    f = size // cells
    out = np.zeros((len(game["turn"]), CHANNELS, cells, cells), np.uint8)
    by_turn = {}
    for s, t in enumerate(game["turn"]):
        by_turn.setdefault(int(t), []).append(s)
    for turn, board, heads, heading, alive in replay(seed, game["moves"], size, game.get("obstacles")):
        for s in by_turn.get(turn, ()):
            view = whole_board(board, heads, heading, alive, int(game["rider"][s]))
            out[s] = view.reshape(CHANNELS, cells, f, cells, f).sum(axis=(2, 4))
    return out
