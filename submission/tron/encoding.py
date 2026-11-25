"""Integer encoding of the game, shared by the standard and the optimized code.

The reference engine (`tron.engine`) speaks strings ("north", "left"); the fast code speaks small
integers in the same order, so converting is an index lookup:

* headings: 0 north, 1 east, 2 south, 3 west (clockwise, as `engine.DIRECTIONS`);
* moves: 0 forward, 1 left, 2 right (as `engine.MOVES`);
* board: uint8, 0 free and 1 trail (as the play() protocol).

A per-game state is five arrays plus the turn counter:

    board   (n, n) uint8      trails
    heads   (R, 2) int32      row, column of every rider
    heading (R,)   int8       current heading
    alive   (R,)   bool
    death   (R,)   int32      turn of death, -1 while alive

Batched states add a leading game axis to each array.
"""

import numpy as np

from submission.tron.engine import DIRECTIONS, MOVES

NORTH, EAST, SOUTH, WEST = 0, 1, 2, 3
FORWARD, LEFT, RIGHT = 0, 1, 2

#: row and column change of one step in each heading
DR = np.array([-1, 0, 1, 0], dtype=np.int32)
DC = np.array([0, 1, 0, -1], dtype=np.int32)
#: heading change of each move
TURN = np.array([0, -1, 1], dtype=np.int32)


def heading_index(direction):
    return DIRECTIONS.index(direction)


def move_name(move):
    return MOVES[move]


def from_protocol(board, position, opponent_heads):
    """Arrays for a play() call: rider 0 is us, the opponents follow in the order given."""
    riders = [position, *opponent_heads]
    heads = np.array([(r, c) for r, c, _ in riders], dtype=np.int32).reshape(-1, 2)
    heading = np.array([heading_index(d) for _, _, d in riders], dtype=np.int8)
    alive = np.ones(len(riders), dtype=np.bool_)
    return np.ascontiguousarray(board, dtype=np.uint8), heads, heading, alive


def from_game(game):
    """The per-game arrays of a reference `TronGame` (copies)."""
    heads = np.array([(r.row, r.col) for r in game.riders], dtype=np.int32)
    heading = np.array([heading_index(r.direction) for r in game.riders], dtype=np.int8)
    alive = np.array([r.alive for r in game.riders], dtype=np.bool_)
    death = np.array([-1 if r.death_turn is None else r.death_turn for r in game.riders], dtype=np.int32)
    return game.board.astype(np.uint8), heads, heading, alive, death
