"""Tournament entry point (spec section 4): play(board, position, opponent_heads) -> move.

The submitted agent is whichever folder under agents/ won the internal competition: the MCTS with the
net1 policy net (experiments/ranking/ranking.ipynb).
"""

from agents.mcts.play import play  # noqa: F401  (the tournament imports play from here)
