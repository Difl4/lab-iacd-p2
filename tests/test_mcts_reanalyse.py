"""Reanalysis: a stored game replayed and its riders' positions searched, written as the generator's shards."""

import numpy as np
import pytest

pytest.importorskip("torch")

from agents.mcts import standard as S                    # noqa: E402
from agents.mcts.train import reanalyse as R              # noqa: E402
from agents.mcts.train import train as T                  # noqa: E402
from agents.mcts.train.generate import play_game          # noqa: E402
from tron.encoding import from_game                       # noqa: E402
from tron.engine import TronGame                          # noqa: E402

RIDERS, SIZE = 4, 24


def _stored(seed):
    """A game as tron.archive.load returns it, played by the generator."""
    d = play_game(seed=seed, riders=RIDERS, size=SIZE, iterations=10, window=7)
    _, heads, heading, _, _ = from_game(TronGame(n_riders=RIDERS, size=SIZE, seed=seed))
    starts = np.concatenate([heads, heading[:, None].astype(np.int32)], axis=1)
    return {"size": SIZE, "starts": starts, "moves": d["moves"], "ranks": d["final_ranks"].astype(float),
            "obstacles": None, "source": "test/games"}


def _ladder(tmp_path):
    table = np.zeros(S.LADDER_SHAPE)
    table[..., 0], table[..., 1:] = 0.8, 0.1
    path = tmp_path / "ladder.npz"
    np.savez_compressed(path, table=table)
    return str(path)


def test_a_stored_game_becomes_a_shard_of_searched_positions(tmp_path, monkeypatch):
    games = {"g1": _stored(3), "g2": _stored(4)}
    monkeypatch.setattr(R.archive, "load", lambda gid: games[gid])
    seen = []
    real = R.nb_search_net

    def spy(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net, straight,
            prev, ladder, hist):
        assert ladder is not None and straight is None
        seen.append(hist.copy())
        return real(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net,
                    straight, prev, ladder, hist)

    monkeypatch.setattr(R, "nb_search_net", spy)
    kw = dict(net="agents/mcts/weights/net1.npz", ladder=_ladder(tmp_path), iterations=40, every=3)
    for gid, seed in (("g1", 90_000_000), ("g2", 90_000_001)):
        assert R._one((gid, seed, str(tmp_path / "out"), kw))[1] > 0
    assert R._one(("g1", 90_000_000, str(tmp_path / "out"), kw))[1] == -1        # done: kept, not redone
    d = np.load(tmp_path / "out" / "seed_90000000.npz")
    assert len(d["visits"]) > 10 and (d["turn"] % 3 == 0).all()
    np.testing.assert_array_equal(d["visits"].sum(axis=1), 40)
    assert ((d["visits"] > 0).sum(axis=1) >= 2).all()
    ranks = games["g1"]["ranks"]
    np.testing.assert_allclose(d["value"], (RIDERS - ranks[d["rider"]]) / (RIDERS - 1))
    assert any((h[:, S.SIDE1] != 0).any() for h in seen)                         # real histories reached the search
    train, test = T.load([tmp_path / "out"], crop=7, test_every=2)
    assert set(test.seed) == {90_000_000} and set(train.seed) == {90_000_001}


def test_the_history_the_search_gets_is_the_game_so_far(tmp_path, monkeypatch):
    game = _stored(5)
    monkeypatch.setattr(R.archive, "load", lambda gid: game)
    by_turn = {}
    real = R.nb_search_net

    def spy(tree, board, heads, heading, alive, i, iterations, *rest):
        by_turn.setdefault(int(board.sum()), rest[-1].copy())
        return real(tree, board, heads, heading, alive, i, iterations, *rest)

    monkeypatch.setattr(R, "nb_search_net", spy)
    R.reanalyse_game("g", 90_000_000, "agents/mcts/weights/net1.npz", _ladder(tmp_path), iterations=10, every=1)
    truth = S.new_history(RIDERS)
    alive = np.ones(RIDERS, bool)
    board, heads, heading = R._position(game)
    from tron.optimized.rules import nb_step
    death = np.full(RIDERS, -1, np.int32)
    checked, turn = 0, 0
    while turn < len(game["moves"]) and alive.sum() > 1:
        cells = int(board.sum())
        if cells in by_turn:
            np.testing.assert_array_equal(by_turn[cells][alive], truth[alive])
            checked += 1
        for i in np.flatnonzero(alive):
            S.history_step(truth, i, int(game["moves"][turn, i]))
        turn = nb_step(board, heads, heading, alive, death, turn, np.asarray(game["moves"][turn], np.int32))
    assert checked >= 5
