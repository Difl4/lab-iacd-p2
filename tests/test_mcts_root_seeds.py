"""The submitted seat's root prior is the mean of twenty MLPs trained alike from different seeds (the deployed one and
weights/fovea_seeds.npz); below the root the deployed MLP alone (experiments/2026-12-03-root-seeds)."""
from pathlib import Path

import numpy as np

from agents.mcts import fovea_root, sharp
from agents.mcts import play as P
from agents.mcts.optimized import nb_net_input, nb_net_policy
from tron.encoding import from_protocol
from tron.engine import TronGame

WEIGHTS = Path(P.__file__).resolve().parent / "weights"


def _x(seed):
    b, heads, heading, alive = from_protocol(*TronGame(16, 128, seed=seed).observation(0))
    return fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))


def test_a_list_of_weights_gives_the_mean_of_their_probabilities():
    one = fovea_root.load(str(WEIGHTS / "fovea_u4_drift.npz"))
    other = tuple(a[3] for a in np.load(WEIGHTS / "fovea_seeds.npz").values())
    x = _x(5)
    mean = (fovea_root.policy(one, x) + fovea_root.policy(other, x)) / 2
    got = fovea_root.policy([one, other], x)
    assert np.allclose(got, mean / mean.sum(), atol=1e-7) and not np.allclose(got, fovea_root.policy(one, x), atol=1e-4)


def test_the_twenty_seeds_are_the_deployed_mlp_and_nineteen_distinct_siblings():
    seeds = sharp.seeds()
    deployed = fovea_root.load(str(WEIGHTS / "fovea_u4_drift.npz"))
    assert len(seeds) == 20 and all(np.array_equal(a, b) for a, b in zip(seeds[0], deployed))
    firsts = [w[0] for w in seeds]
    assert all(f.shape == deployed[0].shape for f in firsts)
    assert len({f.tobytes() for f in firsts}) == 20


def test_the_seat_roots_on_the_seeds_mean_and_keeps_the_deployed_mlp_below(monkeypatch):
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.delenv("ROOT_PRIOR", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "1")
    obs = TronGame(16, 128, seed=93).observation(0)
    sharp._clock.update(filled=None, turn=0)
    sharp.play(*obs)
    got = P._forest["trees"][5][0, 0].copy()
    b, heads, heading, alive = from_protocol(*obs)
    with_net = P.net("MCTS_NET")
    p_net = nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))
    x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
    k = sharp.k_at(0, sharp.K_OPEN, sharp.K_LATE)
    assert np.allclose(got, fovea_root.blend(p_net, fovea_root.policy(sharp.seeds(), x), k), atol=1e-5)
    assert not np.allclose(got, fovea_root.blend(p_net, fovea_root.policy(sharp.weights(), x), k), atol=1e-4)


def test_the_seat_passes_the_seeds_to_the_root_and_the_deployed_mlp_below(monkeypatch):
    seen = {}
    monkeypatch.setattr(P, "_play", lambda *a, **k: seen.update(k) or "forward")
    sharp.play(*TronGame(16, 128, seed=94).observation(0))
    assert seen["root_prior"][0] is sharp.seeds() and seen["node_prior"] is sharp.weights() and seen["shared"]
