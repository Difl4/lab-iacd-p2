"""The baselines as play(board, position, opponent_heads) functions, for evaluations and the GUI.

They run the Numba twins when Numba is installed and the standard ones otherwise; both choose the
same moves. Random numbers come from a module-level generator, so a fresh process is reproducible.
"""

import numpy as np

from tron.encoding import from_protocol, move_name

try:
    from tron.optimized import agents as _impl
    _POLICIES = {"safe_random": _impl.nb_safe_random, "greedy_space": _impl.nb_greedy_space}
    # Compile (or load from cache) now, at import: a first call inside play() would pay it on a move.
    _b = np.zeros((8, 8), np.uint8)
    for _f in _POLICIES.values():
        _f(_b, np.zeros((1, 2), np.int32), np.zeros(1, np.int8), np.ones(1, np.bool_), 0, 0.0)
except ImportError:
    from tron.standard import agents as _impl
    _POLICIES = dict(_impl.POLICIES)

_rng = np.random.default_rng(0)


def _play(policy, board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    return move_name(int(policy(b, heads, heading, alive, 0, _rng.random())))


def safe_random(board, position, opponent_heads):
    return _play(_POLICIES["safe_random"], board, position, opponent_heads)


def greedy_space(board, position, opponent_heads):
    return _play(_POLICIES["greedy_space"], board, position, opponent_heads)


def forward(board, position, opponent_heads):
    """The weakest possible agent: always forward."""
    return "forward"
