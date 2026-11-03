"""Tournament entry point (spec section 4): play(board, position, opponent_heads) -> move.

For now the team's baseline: the move into the most reachable space, avoiding cells an opponent can
also enter (tron.baselines.greedy_space). It uses the Numba kernels when Numba is installed and the
standard Python ones otherwise; the choice and all compilation happen at import, never inside play().
"""

from tron.baselines import greedy_space


def play(board, position, opponent_heads):
    return greedy_space(board, position, opponent_heads)
