"""The straight-on table fitted on generated games: what it counts must be what the riders did."""

import json

import numpy as np
import pytest

from agents.mcts.standard import read_table
from agents.mcts.train import table as T
from agents.mcts.train.generate import play_game


def _shard(tmp_path, seed=5, **kw):
    path = tmp_path / f"seed_{seed:06d}.npz"
    np.savez_compressed(path, **play_game(seed=seed, riders=4, size=32, iterations=30, window=15, **kw))
    return path


def test_the_counts_are_the_decisions_of_riders_that_still_searched(tmp_path):
    shard = _shard(tmp_path)
    d = np.load(shard)
    counts = T.game_counts(shard)
    assert counts[..., 1].sum() <= counts[..., 0].sum()
    assert 0 < counts[..., 0].sum() <= len(d["turn"])          # a decision is a searched move with a choice and straight free
    assert d["isolated"].any()                                 # sealed riders existed and were left out
    searched_straight = sum(d["moves"][t, r] == 0 for t, r in zip(d["turn"], d["rider"]))
    assert counts[..., 1].sum() <= searched_straight
    assert counts[1].sum() > 0 and counts[0].sum() > 0         # both previous moves were seen


def test_the_seed_is_read_from_the_file_name_when_an_older_shard_does_not_store_it(tmp_path):
    shard = _shard(tmp_path)
    d = dict(np.load(shard))
    del d["seed"]
    old = tmp_path / "old" / "seed_000005.npz"
    old.parent.mkdir()
    np.savez_compressed(old, **d)
    np.testing.assert_array_equal(T.game_counts(old), T.game_counts(shard))


def test_a_cell_is_its_own_rate_pulled_to_its_previous_moves_rate():
    counts = np.zeros((2, 2, 5, 2), np.int64)
    counts[0, 1, 4] = (980, 882)                               # went straight, 3 free, open road: 0.9
    counts[0, 1, 0] = (20, 2)                                  # same previous move, a wall one cell ahead: 0.1
    table = T.fit(counts)
    rate = (884 + 1) / (1000 + 2)
    assert table[0, 1, 4] == pytest.approx((882 + 20 * rate) / 1000)
    assert table[0, 1, 0] == pytest.approx((2 + 20 * rate) / 40)
    assert table[0, 0, 2] == pytest.approx(rate)               # nothing seen: the previous move's rate
    assert table[1, 0, 0] == pytest.approx(0.5)                # nothing seen after a turn at all


def test_the_wall_blind_table_has_the_open_road_rate_at_every_distance():
    table = np.arange(20, dtype=float).reshape(2, 2, 5) / 20
    blind = T.wall_blind(table)
    assert blind.shape == table.shape
    for b in range(5):
        np.testing.assert_array_equal(blind[..., b], table[..., 4])


def test_a_written_table_is_read_back_by_the_agent(tmp_path):
    table = np.arange(20, dtype=float).reshape(2, 2, 5) / 20
    T.write(table, tmp_path / "t.json", games=3)
    np.testing.assert_allclose(read_table(tmp_path / "t.json"), table)
    assert json.loads((tmp_path / "t.json").read_text())["games"] == 3


def test_fitting_folders_counts_every_shard_and_refuses_an_empty_one(tmp_path):
    a, b = _shard(tmp_path, 5), _shard(tmp_path, 6)
    table, decisions, games = T.fit_folders([tmp_path])
    assert games == 2 and decisions == int((T.game_counts(a) + T.game_counts(b))[..., 0].sum())
    assert table.shape == (2, 2, 5) and ((table > 0) & (table < 1)).all()
    with pytest.raises(ValueError, match="no games"):
        T.fit_folders([tmp_path / "nothing"])
