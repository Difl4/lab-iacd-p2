"""_play(root_prior=...): the foveated MLP's probabilities are the fresh root's priors (net1's without it); the
seat answers in time from its first call (experiments/2026-11-20-root-prior)."""
import importlib
import time
from pathlib import Path

import numpy as np

from agents.mcts import fovea_root
from agents.mcts import play as P
from agents.mcts.optimized import nb_net_input
from tron.encoding import from_protocol
from tron.engine import TronGame


def _root_priors(monkeypatch, root_prior):
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "64")
    monkeypatch.setenv("MCTS_THREADS", "1")
    game = TronGame(17, 128, seed=22)
    obs = game.observation(0)
    P._play(*obs, "MCTS_NET", root_prior=None if root_prior is None else (root_prior, 1.0))
    tree = P._forest["trees"]
    b, heads, heading, alive = from_protocol(*obs)
    return tree[5][:, 0, :].copy(), (b, heads, heading, alive)


def test_the_prior_replaces_the_nets_at_the_root(monkeypatch):
    w = fovea_root.load(str(P.Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    got, (b, heads, heading, alive) = _root_priors(monkeypatch, w)
    want = fovea_root.policy(w, fovea_root.inputs(b, heads, heading, alive, 0,
                                                  nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    assert np.allclose(got[0], want, atol=1e-6)
    without, _ = _root_priors(monkeypatch, None)
    assert not np.allclose(without[0], want, atol=1e-3)


def test_the_seat_answers_in_time_from_the_first_call(monkeypatch):
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.delenv("MCTS_ITERATIONS", raising=False)
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    game = TronGame(17, 128, seed=23)
    start = time.perf_counter()
    move = agent.play(*game.observation(0))
    assert time.perf_counter() - start < P.LIMIT_S and move in ("forward", "left", "right")


def test_the_strength_runs_from_the_nets_priors_through_the_mlps_to_sharper():
    p_net, p_mlp = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.5, 0.3])
    assert np.allclose(fovea_root.blend(p_net, p_mlp, 0.0), p_net, atol=1e-6)
    assert np.allclose(fovea_root.blend(p_net, p_mlp, 1.0), p_mlp, atol=1e-6)
    sharp = fovea_root.blend(p_net, p_mlp, 2.0)
    assert sharp.argmax() == 1 and sharp[1] > p_mlp[1] and np.isclose(sharp.sum(), 1)
    half = fovea_root.blend(p_net, p_mlp, 0.5)
    assert p_mlp[1] > half[1] > p_net[1]


def test_the_turn_is_counted_from_the_board_and_reset_by_a_new_game():
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    game = TronGame(16, 128, seed=31)
    seen = []
    for t in range(5):
        for i in range(3):                                   # several seats ask in the same turn
            board, _, opp = game.observation(i)
            seen.append((t, agent.turn_of(board, opp)))
        game.step({r.index: "forward" for r in game.alive})
    assert all(t == got for t, got in seen) and len(seen) == 15
    new = TronGame(16, 128, seed=32)
    board, _, opp = new.observation(0)
    assert agent.turn_of(board, opp) == 0


def test_the_compiled_node_prior_is_the_mlp_at_the_root_and_below():
    from agents.mcts.optimized import nb_fovea_prior
    from tron.optimized.rules import nb_step
    w = fovea_root.load(str(P.Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    game = TronGame(16, 128, seed=41)
    b, heads, heading, alive = from_protocol(*game.observation(0))
    args = fovea_root.search_args(w, b, heads, heading, alive, 0)
    want = fovea_root.policy(w, fovea_root.inputs(b, heads, heading, alive, 0,
                                                  nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    assert np.allclose(nb_fovea_prior(args, b, heads, heading, alive, 0), want, atol=1e-5)
    game.step({r.index: "forward" for r in game.alive})          # one turn on: still the root frame's exterior,
    b2, h2, g2, a2 = from_protocol(*game.observation(0))         # the window and heads from the node
    got = nb_fovea_prior(args, b2, h2, g2, a2, 0)
    assert np.isclose(got.sum(), 1, atol=1e-5) and np.all(got > 0)


def test_the_node_prior_seat_answers_in_time_from_the_first_call(monkeypatch):
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.delenv("MCTS_ITERATIONS", raising=False)
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    game = TronGame(16, 128, seed=43)
    start = time.perf_counter()
    move = agent.play_node(*game.observation(0))
    assert time.perf_counter() - start < P.LIMIT_S and move in ("forward", "left", "right")


def test_the_scheduled_strength_slides_from_the_opening_value_to_the_late_one():
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    k = agent.k_at
    assert k(0, 1.0, 0.25) == 1.0 and k(agent.RAMP[0], 1.0, 0.25) == 1.0
    assert k(agent.RAMP[1], 1.0, 0.25) == 0.25 and k(5000, 1.0, 0.25) == 0.25
    mid = (agent.RAMP[0] + agent.RAMP[1]) // 2
    assert 0.25 < k(mid, 1.0, 0.25) < 1.0 and 0.25 < k(mid, 0.25, 1.0) < 1.0


def _gate_file(tmp_path, w):
    from importlib import import_module
    g = import_module("experiments.2026-11-20-root-prior.gate")
    path = tmp_path / "gate.npz"
    np.savez(path, w=np.asarray(w, float), names=np.array(g.NAMES), k_max=g.K_MAX)
    return g, path


def test_the_learned_seat_presets_the_blend_at_the_gates_k(monkeypatch, tmp_path):
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    g, path = _gate_file(tmp_path, [0.7, 0.3, -0.5, 0.4, -0.2, 0.6, 0.8, 0.1])
    monkeypatch.setenv("ROOT_PRIOR_GATE", str(path))
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "64")
    monkeypatch.setenv("MCTS_THREADS", "1")
    game = TronGame(16, 128, seed=51)
    obs = game.observation(0)
    agent.play_learned(*obs)
    got = P._forest["trees"][5][0, 0, :].copy()
    b, heads, heading, alive = from_protocol(*obs)
    w_mlp = agent.weights()
    p_net = nb_net_policy_of(b, heads, heading, alive)
    p_mlp = fovea_root.policy(w_mlp, fovea_root.inputs(b, heads, heading, alive, 0,
                                                       nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP)))
    k = g.k_of(np.load(path)["w"], g.features([0], [int(alive.sum())], p_net[None], p_mlp[None], [4800]))[0]
    assert 0 < k < g.K_MAX
    assert np.allclose(got, fovea_root.blend(p_net, p_mlp, k), atol=1e-5)
    assert agent.last_k() == k


def test_the_learned_seat_measures_its_own_budget_for_the_next_move(monkeypatch, tmp_path):
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    _, path = _gate_file(tmp_path, [0, 0, 0, 0, 0, 0, 0, 1.0])
    monkeypatch.setitem(agent._learned, "iters", 4800.0)    # a seat that has not searched yet (it carries across games)
    monkeypatch.setenv("ROOT_PRIOR_GATE", str(path))
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "300")
    monkeypatch.setenv("MCTS_THREADS", "1")
    game = TronGame(16, 128, seed=52)
    agent.play_learned(*game.observation(0))
    assert np.isclose(agent.last_k(), 1.0)                   # no search seen yet: the label budget, 4800
    assert 290 <= agent.last_iters() <= 310                  # the first move's search, per tree
    game.step({r.index: "forward" for r in game.alive})
    agent.play_learned(*game.observation(0))
    assert np.isclose(agent.last_k(), 2 / (1 + np.exp(-np.log2(agent.last_iters() / 4800))), atol=0.01)


def nb_net_policy_of(b, heads, heading, alive):
    from agents.mcts.optimized import nb_net_policy
    with_net = P.net("MCTS_NET")
    return nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))


def test_the_shared_schedule_seat_searches_one_tree(monkeypatch):
    import importlib
    monkeypatch.delenv("MCTS_SHARED", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "2")
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    game = TronGame(16, 128, seed=87)
    agent.play_s15_05_shared(*game.observation(0))
    assert P._forest["trees"][0].shape[:2] == (1, 2 * P.CAPACITY) and P._forest["trees"][1][0, 0] == 2 * 200


def test_a_candidate_net_replaces_only_the_weights(monkeypatch, tmp_path):
    """agent.play_s15_05_net: the sharp-opening seat searching with the net in S15_NET (22 Nov, Tiago: a net1-like
    net on better data); net1's own file gives play_s15_05's search exactly, another net changes the priors."""
    import importlib
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "2")
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    net1 = Path(P.__file__).resolve().parent / "weights" / "net1.npz"
    game = TronGame(16, 128, seed=89)
    for _ in range(5):
        game.step({r.index: "forward" for r in game.alive})
    obs = game.observation(0)
    agent.play_s15_05(*obs)
    ref = [x.copy() for x in P._forest["trees"]]
    monkeypatch.setenv("S15_NET", str(net1))
    agent.play_s15_05_net(*obs)
    got = P._forest["trees"]
    assert all(np.array_equal(a, b) for a, b in zip(ref, got))
    d = dict(np.load(net1))
    d["wp"] = d["wp"][:, ::-1].copy()                                # a different policy: forward and right swapped
    np.savez(tmp_path / "other.npz", **d)
    monkeypatch.setenv("S15_NET", str(tmp_path / "other.npz"))
    agent.play_s15_05_net(*obs)
    after = P._forest["trees"]                                       # the root's prior is the MLP's alone at k > 1:
    assert not np.array_equal(ref[5][:, 1:50], after[5][:, 1:50])   # the net shows in the priors below it


def test_the_shared_candidate_seat_searches_one_tree_with_the_candidate_net(monkeypatch, tmp_path):
    """agent.play_s15_05_shared_net (22 Nov, Tiago: the candidate net's games on shared trees): one worker makes the
    shared tree deterministic, so net1's own file gives play_s15_05_shared's tree exactly and another net changes it."""
    import importlib
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "1")
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    net1 = Path(P.__file__).resolve().parent / "weights" / "net1.npz"
    game = TronGame(16, 128, seed=91)
    for _ in range(5):
        game.step({r.index: "forward" for r in game.alive})
    obs = game.observation(0)
    agent.play_s15_05_shared(*obs)
    ref = [x.copy() for x in P._forest["trees"]]
    monkeypatch.setenv("S15_NET", str(net1))
    agent.play_s15_05_shared_net(*obs)
    assert all(np.array_equal(a, b) for a, b in zip(ref, P._forest["trees"]))
    d = dict(np.load(net1))
    d["wp"] = d["wp"][:, ::-1].copy()
    np.savez(tmp_path / "other.npz", **d)
    monkeypatch.setenv("S15_NET", str(tmp_path / "other.npz"))
    agent.play_s15_05_shared_net(*obs)
    assert not np.array_equal(ref[5][:, 1:50], P._forest["trees"][5][:, 1:50])


def test_the_shared_node_seat_keeps_the_sharp_root_and_puts_the_mlp_below_it(monkeypatch):
    """agent.play_s15_05_node_shared (22 Nov, Tiago: the MLP on every node with the 8 cores): one shared tree; the root's
    priors are the sharp opening's blend, as the submitted seat's; below the root the MLP's, not net1's (one worker
    makes both trees deterministic)."""
    import importlib
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "1")
    agent = importlib.import_module("experiments.2026-11-20-root-prior.agent")
    game = TronGame(16, 128, seed=93)
    obs = game.observation(0)
    agent.play_s15_05_shared(*obs)
    ref = [x.copy() for x in P._forest["trees"]]
    agent.play_s15_05_node_shared(*obs)
    got = P._forest["trees"]
    assert got[0].shape[:2] == (1, P.CAPACITY)
    assert np.array_equal(ref[5][0, 0], got[5][0, 0])
    used = (ref[5][0, 1:50, 0] >= 0) & (got[5][0, 1:50, 0] >= 0)
    assert used.any() and not np.allclose(ref[5][0, 1:50][used], got[5][0, 1:50][used])
