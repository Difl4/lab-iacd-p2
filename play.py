"""Tournament entry point (spec section 4): play(board, position, opponent_heads) -> move.

The tournament runs only submission/: the agent that won the internal competition, copied there with its compiled
code by `python -m tron.release <module:function>` (submission/RELEASE.json says which agent and commit). Nothing
merged into tron/, agents/ or experiments/ changes what plays until the next release.
"""

from submission.play import play  # noqa: F401  (the tournament imports play from here)
