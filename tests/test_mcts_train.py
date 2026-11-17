"""The pilot's training: held-out games stay held out, crops are centred, and a learnable target is learned."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.mcts.train import train as T   # noqa: E402


def _shard(seed, n, k=7, rng=None):
    rng = rng or np.random.default_rng(seed)
    window = (rng.random((n, 3, k, k)) < 0.3).astype(np.uint8)
    ahead = window[:, 0, k // 2 - 1, k // 2]                     # the cell ahead: blocked or not
    visits = np.where(ahead[:, None] == 1, [0, 7, 3], [10, 0, 0]).astype(np.int32)   # one right answer each
    return dict(window=window, visits=visits, value=(1 - ahead).astype(np.float32),
                territory=rng.random(n).astype(np.float32), alive_count=np.full(n, 17, np.int32),
                turn=np.zeros(n, np.int32), rider=np.zeros(n, np.int32))


def _write(tmp_path, seeds, n=200):
    for s in seeds:
        np.savez(tmp_path / f"seed_{s:06d}.npz", **_shard(s, n))


def test_held_out_games_are_never_trained_on(tmp_path):
    _write(tmp_path, range(20))
    train, test = T.load(tmp_path, crop=7, test_every=5)
    assert set(train.seed) & set(test.seed) == set()
    assert set(test.seed) == {0, 5, 10, 15}


def test_the_crop_keeps_the_centre(tmp_path):
    _write(tmp_path, [1], n=10)
    full, _ = T.load(tmp_path, crop=7, test_every=1000)
    small, _ = T.load(tmp_path, crop=3, test_every=1000)
    np.testing.assert_array_equal(small.window, full.window[:, :, 2:5, 2:5])


def test_a_learnable_target_is_learned(tmp_path):
    """Value and move depend only on the cell ahead: the network must beat the constant guess."""
    _write(tmp_path, range(30))
    train, test = T.load(tmp_path, crop=7, test_every=5)
    model = T.fit(train, hidden=(32,), epochs=30, batch=128, seed=0)
    report = T.evaluate(model, train, test)
    assert report["value_mse"] < 0.5 * report["value_mse_constant"]
    assert report["policy_top1"] > 0.95


def test_the_search_value_target_is_the_roots_visit_weighted_mean(tmp_path):
    rng = np.random.default_rng(3)
    d = _shard(0, 50, rng=rng)
    d["q"] = rng.random((50, 3)).astype(np.float32)
    np.savez(tmp_path / "seed_000001.npz", **d)
    train, _ = T.load(tmp_path, crop=7, test_every=1000, target="search")
    expected = (d["q"] * d["visits"]).sum(1) / d["visits"].sum(1)
    np.testing.assert_allclose(train.value, expected, rtol=1e-6)


def test_the_territory_can_be_an_input(tmp_path):
    _write(tmp_path, [1], n=10)
    plain, _ = T.load(tmp_path, crop=7, test_every=1000)
    more, _ = T.load(tmp_path, crop=7, test_every=1000, territory_input=True)
    assert more.scalars.shape[1] == plain.scalars.shape[1] + 1
    np.testing.assert_allclose(more.scalars[:, -1], more.territory)


def test_several_folders_load_as_one(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    _write(tmp_path / "a", range(0, 10))
    _write(tmp_path / "b", range(10, 20))
    train, test = T.load([tmp_path / "a", tmp_path / "b"], crop=7, test_every=5)
    assert set(train.seed) | set(test.seed) == set(range(20))


def test_a_seed_in_two_folders_is_refused(tmp_path):
    """The same game twice would be trained on twice, or sit on both sides of the held-out split."""
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    _write(tmp_path / "a", [3])
    _write(tmp_path / "b", [3])
    with pytest.raises(ValueError, match="seed 3"):
        T.load([tmp_path / "a", tmp_path / "b"], crop=7)


def _write_mixed(tmp_path, seeds, n=200):
    """Half the samples from cheap searches whose visits point at the wrong move, half from strong ones."""
    for s in seeds:
        d = _shard(s, n)
        cheap = np.arange(n) % 2 == 0
        d["visits"][cheap] = d["visits"][cheap][:, ::-1]           # forward <-> right: wrong answers
        d["iterations"] = np.where(cheap, 50, 800).astype(np.int32)
        np.savez(tmp_path / f"seed_{s:06d}.npz", **d)


def test_the_policy_learns_only_from_strong_searches(tmp_path):
    _write_mixed(tmp_path, range(30))
    train, test = T.load(tmp_path, crop=7, test_every=5)
    model = T.fit(train, hidden=(32,), epochs=30, batch=128, seed=0, policy_min_iterations=800)
    report = T.evaluate(model, train, test, policy_min_iterations=800)
    assert report["policy_samples_test"] == report["samples_test"] // 2
    assert report["policy_top1"] > 0.95                            # the cheap searches' wrong moves are ignored
    assert report["value_mse"] < 0.5 * report["value_mse_constant"]   # the value still learns from every sample


def test_files_without_budgets_count_as_policy_labels(tmp_path):
    _write(tmp_path, [1], n=10)
    data, _ = T.load(tmp_path, crop=7, test_every=1000)
    np.testing.assert_array_equal(data.iterations, -1)
    assert T.policy_mask(data, 800).all()


def test_with_kinds_a_full_search_teaches_and_a_fast_one_only_from_the_policy_budget_up(tmp_path):
    """Playout caps record each sample's kind: a full search is a policy label; a fast one is when its budget reaches
    the policy minimum (a hybrid with fast moves at 800), never without a minimum; a weak rider's never is."""
    from agents.mcts.train.generate import FAST, FULL, WEAK
    d = _shard(1, 9)
    d["iterations"] = np.array([800, 800, 6400, 200, 200, 200, 1600, 50, 900], np.int32)
    d["kind"] = np.array([FULL, FAST, FULL, FAST, FULL, FAST, FULL, WEAK, WEAK], np.int8)
    np.savez(tmp_path / "seed_000001.npz", **d)
    data, _ = T.load(tmp_path, crop=7, test_every=1000)
    np.testing.assert_array_equal(T.policy_mask(data, 800), [1, 1, 1, 0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(T.policy_mask(data, 0), d["kind"] == FULL)


def test_files_without_kinds_keep_the_budget_rule(tmp_path):
    _write(tmp_path, [1], n=10)
    data, _ = T.load(tmp_path, crop=7, test_every=1000)
    np.testing.assert_array_equal(data.kind, -1)


def test_a_net_starts_from_an_exported_one_and_training_moves_it(tmp_path):
    _write(tmp_path, range(10))
    train, _ = T.load(tmp_path, crop=7, test_every=5)
    T.export(T.fit(train, hidden=(16, 8), epochs=1, seed=1).cpu(), 7, tmp_path / "start.npz")
    T.export(T.fit(train, hidden=(16, 8), epochs=0, seed=2, init=tmp_path / "start.npz").cpu(), 7, tmp_path / "same.npz")
    T.export(T.fit(train, hidden=(16, 8), epochs=1, seed=2, init=tmp_path / "start.npz").cpu(), 7, tmp_path / "moved.npz")
    start, same, moved = (np.load(tmp_path / f"{name}.npz") for name in ("start", "same", "moved"))
    for k in ("w0", "b0", "w1", "b1", "wp", "bp", "wv", "bv"):
        np.testing.assert_array_equal(start[k], same[k])
    assert any(not np.array_equal(start[k], moved[k]) for k in ("w0", "wp", "wv"))
    with pytest.raises(ValueError):
        T.fit(train, hidden=(8, 8), epochs=0, init=tmp_path / "start.npz")
