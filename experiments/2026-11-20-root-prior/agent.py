"""Main's MCTS with the foveated MLP's root priors (agents/mcts/fovea_root.py; 14 Nov net arena: main + this prior
ahead of main by 0.49 places [0.09, 0.88] over 480 games at 800 fixed iterations, one core). Everything else is
play()'s own defaults, so a game seating play() and this measures the prior alone.

    seat: experiments.2026-11-20-root-prior.agent:play      (ROOT_PRIOR overrides the weights file)

The prior's strength k (fovea_root.blend: 0 net1's priors, 1 the MLP's, 2 sharpened): play reads ROOT_PRIOR_K
(default 1); play_k0, play_k05, play_k2 fix it, to seat several strengths in one game.
"""
import os
from pathlib import Path

import numpy as np

from agents.mcts import fovea_root
from agents.mcts import play as P
from agents.mcts.sharp import RAMP, WEIGHTS, k_at, turn_of, weights  # noqa: F401  (seats and scripts read them here)


def _with(k):
    return lambda board, position, opponent_heads: P._play(board, position, opponent_heads, "MCTS_NET",
                                                           root_prior=(weights(), k))


def play(board, position, opponent_heads):
    return _with(float(os.environ.get("ROOT_PRIOR_K", "1")))(board, position, opponent_heads)


play_k0, play_k05, play_k2 = _with(0.0), _with(0.5), _with(2.0)


def play_node(board, position, opponent_heads):
    """The MLP's priors at EVERY node of our search, not just the root (optimized.nb_fovea_prior; 14 Nov: 35 us a
    prior against net1's 7.8, 0.83x the iterations)."""
    return P._play(board, position, opponent_heads, "MCTS_NET", node_prior=weights())


SPLIT = 200          # the arena's territory gap opened between turns 200 and 300


def play_open(board, position, opponent_heads):
    """The prior (k 1) only before turn SPLIT; main after."""
    t = turn_of(board, opponent_heads)
    return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(weights(), 1.0) if t < SPLIT else None)


def play_late(board, position, opponent_heads):
    """Main before turn SPLIT; the prior (k 1) from then on."""
    t = turn_of(board, opponent_heads)
    return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(weights(), 1.0) if t >= SPLIT else None)


def _warm():
    """The prior's inputs compiled, its weights read and the search with the per-node prior compiled at import, never
    inside play() (the arguments as _search passes them: plain, and with the opponent table)."""
    from agents.mcts.optimized import nb_net_input
    b = np.zeros((fovea_root.N, fovea_root.N), np.uint8)
    heads = np.array([[10, 10], [60, 60]], np.int32)
    b[heads[:, 0], heads[:, 1]] = 1
    heading, alive = np.zeros(2, np.int8), np.ones(2, np.bool_)
    fovea_root.policy(weights(), fovea_root.inputs(b, heads, heading, alive, 0,
                                                   nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    args = fovea_root.search_args(weights(), b, heads, heading, alive, 0)
    tree = P.new_forest(2, 64, 1)
    P.search_net(tree, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, **P.KNOBS_OFF, fovea=args)
    P.search_net(tree, b, heads, heading, alive, 0, 4, P._no_weights(), 1, 1.0, 1, straight=P.straight_table(0.5),
                 prev=np.zeros(2, np.int32), **P.KNOBS_OFF, fovea=args)


_warm()


def _scheduled(k_open, k_late, shared=None):
    def seat(board, position, opponent_heads):
        k = k_at(turn_of(board, opponent_heads), k_open, k_late)
        return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(weights(), k), shared=shared)
    return seat


play_s1_025 = _scheduled(1.0, 0.25)          # strong opening, mild late
play_s025_1 = _scheduled(0.25, 1.0)          # mild opening, strong late
play_s15_05 = _scheduled(1.5, 0.5)           # sharpened opening, the sweep's best late
play_s15_05_shared = _scheduled(1.5, 0.5, shared=True)   # one tree for every core (21 Nov: the deeper tree)


def play_s15_05_node_shared(board, position, opponent_heads):
    """play_s15_05_shared with the MLP's priors at every node below the root as well (22 Nov, Tiago: the MLP on every
    node with the 8 cores); the root keeps the sharp opening's blend."""
    k = k_at(turn_of(board, opponent_heads), 1.5, 0.5)
    return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(weights(), k), node_prior=weights(),
                   shared=True)


def _netted(shared=None):
    """play_s15_05 (or its shared tree) searching with the net in S15_NET instead of net1, everything else the same
    (22 Nov, Tiago: a net1-like net on better data); read at every call."""
    def seat(board, position, opponent_heads):
        k = k_at(turn_of(board, opponent_heads), 1.5, 0.5)
        return P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(weights(), k), shared=shared,
                       weights=os.environ["S15_NET"])
    return seat


play_s15_05_net = _netted()
play_s15_05_shared_net = _netted(shared=True)    # 22 Nov, Tiago: the candidate's games on shared trees


# The learned strength (21 Nov, Tiago: a continuous k per move): k = gate.k_of(w, gate.features(...)) at every root,
# w fitted by k_fit.py on reference set v2's half B (ROOT_PRIOR_GATE overrides the file). The budget feature is the
# previous search's iterations per tree, as this seat measured them (the label budget, 4800, before its first search).
GATE = Path(__file__).resolve().parent / "kgate.npz"
_learned = {"iters": 4800.0, "k": None}


def gate_weights():
    path = os.environ.get("ROOT_PRIOR_GATE", str(GATE))
    if _learned.get("path") != path:
        _learned.update(path=path, w=np.load(path)["w"])
    return _learned["w"]


def last_k():
    return _learned["k"]


def last_iters():
    return _learned["iters"]


def play_learned(board, position, opponent_heads):
    from . import gate
    from tron.encoding import from_protocol
    from agents.mcts.optimized import nb_net_input, nb_net_policy
    turn = turn_of(board, opponent_heads)
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    with_net, mlp = P.net("MCTS_NET"), weights()
    p_net = nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))
    p_mlp = fovea_root.policy(mlp, fovea_root.inputs(b, heads, heading, alive, 0,
                                                     nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    k = float(gate.k_of(gate_weights(), gate.features([turn], [int(alive.sum())], p_net[None], p_mlp[None],
                                                      [_learned["iters"]]))[0])
    _learned["k"] = k
    before = P._forest.get("trees")
    marker = None if before is None else int(before[1][:, 0].sum())
    move = P._play(board, position, opponent_heads, "MCTS_NET", root_prior=(mlp, k))
    after = P._forest.get("trees")
    if after is not None and (after is not before or int(after[1][:, 0].sum()) != marker):
        _learned["iters"] = float(max(1, after[1][:, 0].mean()))      # a search ran: no reuse, so its root's visits
    return move
