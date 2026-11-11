"""Tournament entry point: the search in search.py, called on the play() protocol's arguments."""

import numpy as np

from agents.mm_paranoid_all.search import nb_territory
from tron.encoding import from_protocol, move_name

from .search import nb_fill_move, nb_isolated, policy

_board, _heads, _alive = np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.int32), np.ones(2, np.bool_)
nb_territory(_board, _heads, _alive)                       # compile now, not inside play()
nb_isolated(_board, _heads, _alive, 0)
nb_fill_move(_board, _heads, np.zeros(2, np.int8), 0)


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))
