"""Tournament entry point (spec section 4): play(board, position, opponent_heads) -> move.

The submitted agent is whichever folder under agents/ won the internal competition; for now, the
greedy_space baseline.
"""

from agents.greedy_space.play import play  # noqa: F401  (the tournament imports play from here)
