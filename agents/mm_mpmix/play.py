"""Tournament entry point: MP-Mix (search.py) on the play() protocol's arguments. mm_brs_fast's search compiles at
import; the rest is compiled here, not inside play()."""

import numpy as np

from agents.mm_table.opponents import TABLE, move_probs, predicted_move
from tron.encoding import from_protocol, move_name
from tron.optimized.features import nb_territory

from .search import nb_fill_move, nb_isolated, policy

_board, _heads, _alive = np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.int32), np.ones(2, np.bool_)
_heading, _prev = np.zeros(2, np.int8), np.zeros(2, np.int64)
nb_territory(_board, _heads, _alive)
nb_isolated(_board, _heads, _alive, 0)
nb_fill_move(_board, _heads, _heading, 0)
move_probs(_board, _heads, _heading, _prev, 0, TABLE)
predicted_move(_board, _heads, _heading, _prev, 0, TABLE)


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))
