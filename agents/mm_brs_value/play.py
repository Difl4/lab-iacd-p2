"""Tournament entry point for mm_brs_value (search.py loads the weights and compiles at import).

play uses MM_VALUE's weights, play_b MM_VALUE_B's, so two nets can sit in the same game."""

from tron.encoding import from_protocol, move_name

from . import search


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(search.policy(b, heads, heading, alive, 0, 0.0, search.WEIGHTS)))


def play_b(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(search.policy(b, heads, heading, alive, 0, 0.0, search.WEIGHTS_B)))
