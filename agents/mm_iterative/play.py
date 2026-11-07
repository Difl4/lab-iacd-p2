"""Tournament entry point: the search in search.py, called on the play() protocol's arguments."""

import numpy as np

from tron.encoding import from_protocol, move_name

from .search import nb_territory, policy

nb_territory(np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.int32), np.ones(2, np.bool_))   # compile now, not inside play()


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))
