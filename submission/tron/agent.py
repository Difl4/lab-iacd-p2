"""Turn an agent folder into a play(board, position, opponent_heads) function.

An agent is a package under `agents/`, with any of:

    standard.py    policy(board, heads, heading, alive, me, u) -> move   readable, the reference
    optimized.py   nb_policy(same arguments) -> move                     its Numba twin
    play.py        play = make_play(__package__)                         the tournament entry point

Arrays are those of `tron.encoding`; `me` is the rider to move and `u` a uniform random number in
[0, 1), passed in so both twins choose the same move. An agent that is not a per-move policy (a
learned model, a search with its own state) writes its own play() instead and skips the twins.
"""

import importlib

import numpy as np

from submission.tron.encoding import from_protocol, move_name


def compiled_policy(package):
    """The agent's compiled nb_policy, or None when it has no twin or Numba is not installed."""
    try:
        return importlib.import_module(f"{package}.optimized").nb_policy
    except ModuleNotFoundError as e:
        if e.name in ("numba", f"{package}.optimized"):
            return None
        raise


def load_policy(package):
    """(policy, compiled) — the Numba twin when available, otherwise the standard policy."""
    nb = compiled_policy(package)
    if nb is not None:
        return nb, True
    return importlib.import_module(f"{package}.standard").policy, False


def warm_up(policy):
    """Call a policy once on a tiny board, so compiling (or loading the cache) happens now."""
    b = np.zeros((8, 8), np.uint8)
    policy(b, np.zeros((1, 2), np.int32), np.zeros(1, np.int8), np.ones(1, np.bool_), 0, 0.0)


def make_play(package, seed=0):
    """play() for the agent in `package`: picks its twin, compiles at import, never inside play()."""
    policy, compiled = load_policy(package)
    if compiled:
        warm_up(policy)
    rng = np.random.default_rng(seed)

    def play(board, position, opponent_heads):
        b, heads, heading, alive = from_protocol(board, position, opponent_heads)
        return move_name(int(policy(b, heads, heading, alive, 0, rng.random())))

    play.policy = policy
    return play
