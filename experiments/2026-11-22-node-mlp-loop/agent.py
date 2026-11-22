"""The loop's seats: the submitted agent (agents/mcts/sharp.py: the sharp opening's root blend, k_at(turn, K_OPEN,
K_LATE)) with the foveated MLP's priors at every node below the root too, from a weights file each seat reads at every
call, so one game seats two generations:

    play     LOOP_MLP      (default: the submitted MLP, agents/mcts/weights/fovea_u4_drift.npz)
    play_b   LOOP_MLP_B

The tree is shared by the workers when MCTS_SHARED=1 (the tournament's 8 cores), a forest otherwise (one core a seat in
self-play and the first gate).
"""
import os

from agents.mcts import fovea_root, sharp
from agents.mcts import play as P


def mlp(variable):
    return fovea_root.load(os.environ.get(variable) or str(sharp.WEIGHTS))


def _seat(variable):
    def seat(board, position, opponent_heads):
        w = mlp(variable)
        k = sharp.k_at(sharp.turn_of(board, opponent_heads), sharp.K_OPEN, sharp.K_LATE)
        return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(w, k), node_prior=w)
    return seat


play = _seat("LOOP_MLP")
play_b = _seat("LOOP_MLP_B")


def _warm():
    """The search with the per-node prior compiled at import, never inside a move: forest and shared tree, plain and
    with the opponent table (the arguments as _search passes them)."""
    import numpy as np
    b = np.zeros((fovea_root.N, fovea_root.N), np.uint8)
    heads = np.array([[10, 10], [60, 60]], np.int32)
    b[heads[:, 0], heads[:, 1]] = 1
    heading, alive = np.zeros(2, np.int8), np.ones(2, np.bool_)
    args = fovea_root.search_args(mlp("LOOP_MLP"), b, heads, heading, alive, 0)
    tree = P.new_forest(2, 64, 1)
    table = dict(straight=P.straight_table(0.5), prev=np.zeros(2, np.int32))
    P.search_net(tree, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **P.KNOBS_OFF, fovea=args)
    P.search_net(tree, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **table, **P.KNOBS_OFF, fovea=args)
    view = tuple(x[0] for x in P.new_forest(1, 64, 0))
    rngs = np.ones((2, 1), np.uint64)
    P.shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **P.KNOBS_OFF,
                        fovea=args)
    P.shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **table,
                        **P.KNOBS_OFF, fovea=args)


_warm()
