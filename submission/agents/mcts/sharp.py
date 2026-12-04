"""The submitted agent: the MCTS with net1 (agents.mcts.play) on one tree that every core searches at once
(play.shared_on), whose fresh roots start from net1's priors blended with the foveated MLP's (agents/mcts/fovea_root.py),
sharpened in the opening and softened later, and whose nodes below the root take the MLP's priors
(experiments/2026-11-20-root-prior). The root's MLP priors are the mean of twenty MLPs trained alike from different
seeds, the deployed one and nineteen siblings (experiments/2026-12-03-root-seeds).
"""
import os
from pathlib import Path

import numpy as np

from submission.agents.mcts import fovea_root
from submission.agents.mcts import play as P

WEIGHTS = Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"


def weights():
    return fovea_root.load(os.environ.get("ROOT_PRIOR", str(WEIGHTS)))


SEEDS = WEIGHTS.parent / "fovea_seeds.npz"       # the nineteen siblings, each key stacked over the seeds
_seeds = {}


def seeds():
    """The deployed MLP's weights and its nineteen siblings', a list fovea_root.policy averages."""
    if "list" not in _seeds:
        d = np.load(SEEDS)
        keys = ("w0", "b0", "w1", "b1", "wp", "bp")
        _seeds["list"] = [weights()] + [tuple(np.ascontiguousarray(d[k][s], dtype=np.float32) for k in keys)
                                        for s in range(d["w0"].shape[0])]
    return _seeds["list"]


# The game turn, which play() is not told (20 Nov, Tiago: do the opening's decisions pay off later?): every seat sees
# the same board in a turn and the board grows every turn, so the turn advances when the filled-cell count grows; a
# board holding no more cells than heads is a new game.
_clock = {"filled": None, "turn": 0}


def turn_of(board, opponent_heads):
    filled = int(np.count_nonzero(np.asarray(board)))
    if _clock["filled"] is None or filled <= len(opponent_heads) + 1 or filled < _clock["filled"]:
        _clock.update(filled=filled, turn=0)
    elif filled > _clock["filled"]:
        _clock.update(filled=filled, turn=_clock["turn"] + 1)
    return _clock["turn"]


# The strength along the game (20 Nov, Tiago: vary k along the timeline): k_open until RAMP[0], k_late from RAMP[1],
# linear between. The sweep (72 games at 1 s): fixed 0.5 and 1 both ~0.85 places ahead of main, 2 behind it; games
# last ~1000-1350 turns with --stop-sealed, and the territory gap opened between turns 200 and 300.
RAMP = (100, 400)
K_OPEN, K_LATE = 1.5, 0.5        # the schedule that beat main (21 Nov)


def k_at(turn, k_open, k_late):
    a, b = RAMP
    f = min(1.0, max(0.0, (turn - a) / (b - a)))
    return k_open + f * (k_late - k_open)


def play(board, position, opponent_heads):
    k = k_at(turn_of(board, opponent_heads), K_OPEN, K_LATE)
    w = weights()
    return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(seeds(), k), node_prior=w, shared=True)


def _warm():
    """The root prior's inputs and the shared search (with and without the MLP below the root) compiled, the weights
    read and the shared tree allocated at import, never inside play()."""
    from submission.agents.mcts.optimized import nb_net_input, nb_net_policy
    b = np.zeros((fovea_root.N, fovea_root.N), np.uint8)
    heads = np.array([[10, 10], [60, 60]], np.int32)
    b[heads[:, 0], heads[:, 1]] = 1
    heading, alive = np.zeros(2, np.int8), np.ones(2, np.bool_)
    fovea_root.policy(seeds(), fovea_root.inputs(b, heads, heading, alive, 0,
                                                   nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    nb_net_policy(P._no_weights(), nb_net_input(b, heads, heading, alive, 0, 1))
    P.warm_shared()
    args = fovea_root.search_args(weights(), b, heads, heading, alive, 0)   # the MLP below the root, as _search passes it
    view = tuple(x[0] for x in P.new_forest(1, 64, 0))
    rngs = np.ones((2, 1), np.uint64)
    P.shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **P.KNOBS_OFF,
                        fovea=args)
    P.shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1,
                        straight=P.straight_table(0.5), prev=np.zeros(2, np.int32), **P.KNOBS_OFF, fovea=args)


_warm()
