"""Every model on one scale: the rating from who outlived whom, over saved tron.evaluate runs."""

import json

import numpy as np
import pytest

from tron import ranking


def _game(order, mode="full"):
    """A game where the models finish in `order` (first = rank 1), one seat each."""
    return {"seats": [(m, float(k + 1)) for k, m in enumerate(order)], "mode": mode, "run": "t"}


def _field(n, seed=0):
    """A > B > C > D: each game shuffles them by noisy strength."""
    rng = np.random.default_rng(seed)
    strength = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0}
    out = []
    for _ in range(n):
        noisy = {m: s + rng.normal(0, 1.0) for m, s in strength.items()}
        out.append(_game(sorted(noisy, key=noisy.get, reverse=True)))
    return out


def test_the_rating_orders_models_by_strength_with_intervals():
    rows = ranking.rating(_field(300), resamples=200)
    assert [r["model"] for r in rows] == ["A", "B", "C", "D"]
    for r in rows:
        assert r["low"] <= r["score"] <= r["high"] and r["games"] == 300
    assert abs(sum(r["score"] for r in rows)) < 1e-6                  # centred: 0 is the average model
    assert rows[0]["low"] > rows[1]["high"]                            # 300 games separate A from B


def test_models_that_never_share_a_game_are_still_rated_through_the_others():
    games = [_game(["A", "B"]) for _ in range(30)] + [_game(["B", "C"]) for _ in range(30)]
    rows = ranking.rating(games, resamples=50)
    assert [r["model"] for r in rows] == ["A", "B", "C"]


def test_head_to_head_shares_add_to_one():
    models, share, count = ranking.head_to_head(_field(100))
    for i in range(len(models)):
        for j in range(len(models)):
            if i != j:
                assert share[i][j] + share[j][i] == pytest.approx(1.0) and count[i][j] == count[j][i] == 100


def _run_file(path, lineup, ranks, stop_sealed=False, size=128):
    path.write_text(json.dumps({"lineup": lineup, "size": size, "max_turns": 2000, "seeds": list(range(len(ranks))),
                                "results": [[{"rank": r, "survived": 10, "incidents": 0, "times": [0.5] * 3} for r in g]
                                            for g in ranks], "moves": [None] * len(ranks), "stop_sealed": stop_sealed}))


def test_runs_load_with_their_names_and_mode(tmp_path):
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    _run_file(run / "a.json", ["agents.x.play:play", "agents.x.play:play_b", "agents.y.play:play"], [[1, 2, 3], [3, 1, 2]])
    _run_file(run / "b.json", ["agents.x.play:play", "agents.x.play:play_b", "agents.y.play:play"], [[2, 1, 3]], stop_sealed=True)
    (run / "names.json").write_text(json.dumps({"agents.x.play:play": "x net0", "agents.x.play:play_b": "x net1"}))
    games = ranking.load(tmp_path / "runs", riders=3)
    assert len(games) == 3 and sorted(g["mode"] for g in games) == ["full", "full", "open"]
    assert games[0]["seats"][2][0] == "y"                              # unnamed entries: the agent's folder
    assert {m for g in games for m, _ in g["seats"]} == {"x net0", "x net1", "y"}
    assert ranking.load(tmp_path / "runs", riders=17) == []            # only the asked setting counts


def test_adding_a_run_keeps_only_what_the_ranking_reads(tmp_path):
    src = tmp_path / "src.json"
    _run_file(src, ["agents.x.play:play", "agents.y.play:play"], [[1, 2], [2, 1]])
    ranking.add(tmp_path / "runs", "weekend", [src], {"agents.x.play:play": "x net0"})
    copied = json.loads((tmp_path / "runs" / "weekend" / "src.json").read_text())
    assert "times" not in copied["results"][0][0] and "moves" not in copied
    assert ranking.load(tmp_path / "runs", riders=2) == ranking.load_files([src], {"agents.x.play:play": "x net0"},
                                                                          run="weekend", riders=2)
    with pytest.raises(ValueError):
        ranking.add(tmp_path / "runs", "weekend", [src], {})           # a run is added once
