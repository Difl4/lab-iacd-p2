"""Tournament entry point (spec section 4): play(board, position, opponent_heads) -> move.

The submitted agent is whichever folder under agents/ won the internal competition: the MCTS with the
net1 policy net on one tree shared by every core, its roots led by the foveated MLP's priors
(agents/mcts/sharp.py; experiments/2026-11-20-root-prior).
"""

from agents.mcts.sharp import play  # noqa: F401  (the tournament imports play from here)
