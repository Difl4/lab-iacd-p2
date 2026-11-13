"""The generation loop: play with the best net, train a candidate, keep it only if it wins; resumable."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from agents.mcts.train import loop as L   # noqa: E402

TINY = dict(games=2, riders=3, size=24, iterations=20, window=15, crop=7, hidden=(16, 8), epochs=1,
            eval_games=2, eval_field=2, eval_iterations=10, eval_threads=1, workers=1, test_every=2)
CHECK_TINY = dict(eval_games=2, size=24, eval_field=2, eval_iterations=10, eval_threads=1, puct=1.0, workers=1)


def test_the_paired_difference_is_old_rank_minus_new_rank():
    d = L.paired([1, 3, 2, 4], [2, 3, 1, 1])
    assert d["mean"] == pytest.approx((-1 + 0 + 1 + 3) / 4)       # old - new: positive = new ranks better
    assert d["games"] == 4 and d["low"] <= d["mean"] <= d["high"]


@pytest.mark.parametrize("mean, low, accepted", [
    (0.5, 0.1, True),
    (0.5, -1.0, False),        # better on average but the interval includes no gain: not promoted
    (0.0, -0.5, False),
    (-0.2, -1.0, False),
])
def test_a_candidate_is_kept_only_when_its_interval_shows_it_ranks_better(tmp_path, monkeypatch, mean, low, accepted):
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": mean, "low": low, "high": 1, "games": 2})
    state = L.run_generation(tmp_path, 1, best="", seed_data=[], **TINY)
    assert (state["best"] == str(tmp_path / "gen_001" / "candidate.npz")) == accepted
    assert json.loads((tmp_path / "state.json").read_text()) == state


def test_a_generation_writes_games_a_candidate_and_its_gate(tmp_path):
    state = L.run_generation(tmp_path, 1, best="", seed_data=[], **TINY)
    gen = tmp_path / "gen_001"
    games = sorted((gen / "games").glob("seed_*.npz"))
    assert len(games) == TINY["games"]
    with np.load(games[0]) as d:
        assert str(d["net"]) == ""                          # generation 1 played with the starting net
    assert (gen / "candidate.npz").exists()
    report = json.loads((gen / "gate.json").read_text())
    assert report["games"] == TINY["eval_games"] and "mean" in report
    assert state["generation"] == 1


def test_a_finished_generation_is_not_redone(tmp_path, monkeypatch):
    L.run_generation(tmp_path, 1, best="", seed_data=[], **TINY)
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "gen_001").rglob("*") if p.is_file()}
    def refuse(*a, **k):
        raise AssertionError("redone")
    monkeypatch.setattr(L, "generate", refuse)
    monkeypatch.setattr(L, "gate", refuse)
    monkeypatch.setattr(L.T, "fit", refuse)
    L.run_generation(tmp_path, 1, best="", seed_data=[], **TINY)
    assert stamps == {p: p.stat().st_mtime_ns for p in (tmp_path / "gen_001").rglob("*") if p.is_file()}


def test_generations_never_share_seeds():
    seen = set()
    for g in range(1, 50):
        seeds = set(L.game_seeds(g, 500)) | set(L.eval_seeds(g, 200)) | set(L.check_seeds(g, 200))
        assert not seeds & seen and min(seeds) >= 1_000_000          # the pilot used seeds below that
        seen |= seeds


def test_a_generation_plays_and_gates_with_its_opponent_model(tmp_path, monkeypatch):
    seen = {}
    def gate(*a, **k):
        seen.update(k)
        return {"mean": 0.0, "low": -1, "high": 1, "games": 2}
    monkeypatch.setattr(L, "gate", gate)
    net = str(tmp_path / "start.npz")
    L.T.export(L.T.Net(7, (16, 8), 1), 7, net)
    L.run_generation(tmp_path, 1, best=net, seed_data=[], opponents=3, **TINY)
    with np.load(next((tmp_path / "gen_001" / "games").glob("seed_*.npz"))) as d:
        assert int(d["opponents"]) == 3
    assert seen["opponents"] == 3


@pytest.mark.parametrize("gain, expected", [(0.4, 7), (0.0, 7), (-0.3, 0)])
def test_the_opponent_model_is_switched_on_unless_it_ranks_worse(tmp_path, monkeypatch, gain, expected):
    calls = []
    def compare(*a, **k):
        calls.append(k)
        return {"mean": gain, "low": -1, "high": 1, "games": 2}
    monkeypatch.setattr(L, "compare_opponents", compare)
    (tmp_path / "settings.json").write_text(json.dumps({"check_opponents": 7}))
    assert L.opponents_for(tmp_path, 2, "best.npz", **CHECK_TINY) == expected
    assert L.opponents_for(tmp_path, 3, "best.npz", **CHECK_TINY) == expected     # decided once
    assert len(calls) == 1
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["opponents"] == expected and settings["opponents_check"]["mean"] == gain


def test_without_a_net_the_opponent_check_waits(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "compare_opponents", lambda *a, **k: pytest.fail("no net to model opponents with"))
    (tmp_path / "settings.json").write_text(json.dumps({"check_opponents": 7}))
    assert L.opponents_for(tmp_path, 1, "", **CHECK_TINY) == 0
    assert "opponents" not in json.loads((tmp_path / "settings.json").read_text())


def test_no_settings_file_means_no_opponent_model(tmp_path):
    assert L.opponents_for(tmp_path, 1, "best.npz", **CHECK_TINY) == 0


@pytest.mark.parametrize("settings, expected", [({}, [100, 100, 100, 100]),
                                                ({"games_growth": 2}, [100, 200, 400, 800]),
                                                ({"games_growth": 1.5}, [100, 150, 225, 337])])
def test_games_per_generation_follow_the_settings(tmp_path, settings, expected):
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert [L.games_for(tmp_path, g, 100) for g in range(1, 5)] == expected


def test_grown_generations_never_share_seeds():
    seeds = [set(L.game_seeds(g, 100 * 2 ** (g - 1))) for g in range(1, 12)]
    assert sum(map(len, seeds)) == len(set().union(*seeds))


def test_a_generation_plays_with_budgets_and_trains_the_policy_on_strong_searches(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": 0.0, "low": -1, "high": 1, "games": 2})
    L.run_generation(tmp_path, 1, best="", seed_data=[], budgets=(30, 60), weak=2, policy_min_iterations=45,
                     **TINY)                                   # TINY plays 20: one strong rider, two weak
    gen = tmp_path / "gen_001"
    for path in (gen / "games").glob("seed_*.npz"):
        with np.load(path) as d:
            assert sorted(d["budgets"] == TINY["iterations"]) == [False, False, True]
            weak = d["budgets"][d["budgets"] != TINY["iterations"]]
            assert ((weak >= 30) & (weak <= 60)).all()
    report = json.loads((gen / "train.json").read_text())
    assert report["policy_min_iterations"] == 45


@pytest.mark.parametrize("settings, expected", [
    (None, (None, None, 0)),
    ({"budgets": [50, 1600], "policy_min_iterations": 800}, ((50, 1600), None, 800)),
    ({"budgets": [25, 400], "weak_riders": 8, "policy_min_iterations": 800}, ((25, 400), 8, 800)),
    ({"opponents": 7}, (None, None, 0)),
])
def test_budgets_come_from_the_settings(tmp_path, settings, expected):
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.budget_settings(tmp_path) == expected


# --- the head-to-head gate: candidate and best seated in the same games -------------------------

def _fake_evaluate(candidate_rank_first, calls):
    """A stand-in for tron.evaluate: the candidate's seats (play_b) take the best ranks in every game."""
    def run(cmd, env, **kwargs):
        seats = [s for s in cmd[cmd.index("tron.evaluate") + 1:] if ":" in s]
        games = int(cmd[cmd.index("--games") + 1])
        calls.append((seats, env["MCTS_NET"], env["MCTS_NET_B"], int(cmd[cmd.index("--seed") + 1]), games))
        b_seats = [i for i, s in enumerate(seats) if s.endswith(":play_b")]
        order = b_seats + [i for i in range(len(seats)) if i not in b_seats]
        if not candidate_rank_first:
            order = order[::-1]
        ranks = {seat: rank + 1 for rank, seat in enumerate(order)}
        out = cmd[cmd.index("--out") + 1]
        from pathlib import Path
        Path(out).write_text(json.dumps({"lineup": seats, "results": [
            [{"rank": ranks[i]} for i in range(len(seats))] for _ in range(games)]}))
    return run


@pytest.mark.parametrize("candidate_better", [True, False])
def test_the_head_to_head_gate_seats_both_nets_in_the_same_games(tmp_path, monkeypatch, candidate_better):
    calls = []
    monkeypatch.setattr(L.subprocess, "run", _fake_evaluate(candidate_better, calls))
    result = L.head_to_head("best.npz", "cand.npz", tmp_path, range(100, 104), size=24, pairs=2, field=1,
                            iterations=10, threads=1, puct=1.0, workers=1, opponents=7)
    assert result["games"] == 4 and (result["mean"] > 0) == candidate_better
    assert result["mean"] == pytest.approx(2.0 if candidate_better else -2.0)  # 2 seats each: ranks 1,2 vs 3,4
    firsts = []
    for seats, net, net_b, seed, games in calls:
        assert (net, net_b) == ("best.npz", "cand.npz")
        assert sorted(seats) == sorted(["agents.mcts.play:play"] * 2 + ["agents.mcts.play:play_b"] * 2
                                       + [L.FIELD_AGENT])
        firsts.append(seats[0])
    assert sorted(firsts) == ["agents.mcts.play:play", "agents.mcts.play:play_b"]   # each net leads half
    assert sorted(s for c in calls for s in range(c[3], c[3] + c[4])) == [100, 101, 102, 103]


@pytest.mark.parametrize("settings, expected", [
    (None, None),
    ({"opponents": 7}, None),
    ({"gate": {"pairs": 8, "field": 1}}, (8, 1)),
])
def test_the_gate_comes_from_the_settings(tmp_path, settings, expected):
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.gate_settings(tmp_path) == expected


def test_a_generation_gates_head_to_head_when_the_settings_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "gate", lambda *a, **k: pytest.fail("the greedy-field gate ran"))
    seen = {}
    def h2h(best, candidate, folder, seeds, size, pairs, field, *a, **k):
        seen.update(pairs=pairs, field=field, games=len(seeds))
        return {"mean": 0.5, "low": 0.1, "high": 0.9, "games": len(seeds)}
    monkeypatch.setattr(L, "head_to_head", h2h)
    state = L.run_generation(tmp_path, 1, best="", seed_data=[], head_to_head_gate=(8, 1), **TINY)
    assert seen == {"pairs": 8, "field": 1, "games": TINY["eval_games"]}
    report = json.loads((tmp_path / "gen_001" / "gate.json").read_text())
    assert report["gate"] == "head_to_head" and report["accepted"]
    assert state["best"].endswith("candidate.npz")


def test_the_head_to_head_gate_runs_real_games(tmp_path):
    result = L.head_to_head("", "", tmp_path, range(7, 9), size=24, pairs=1, field=1, iterations=10, threads=1,
                            puct=1.0, workers=1)
    assert result["games"] == 2 and result["low"] <= result["mean"] <= result["high"]


# --- the training window: only the last n generations' games -------------------------------------

def _folders_trained_on(tmp_path, monkeypatch, g, **kwargs):
    seen = []
    real = L.T.load
    def load(folders, *a, **k):
        seen.extend(str(f) for f in folders)
        return real(folders, *a, **k)
    monkeypatch.setattr(L.T, "load", load)
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": 0.0, "low": -1, "high": 1, "games": 2})
    for k in range(1, g + 1):
        seen.clear()
        L.run_generation(tmp_path, k, best="", seed_data=[str(tmp_path / "pilot")], **kwargs, **TINY)
    return seen


def test_without_a_window_a_candidate_trains_on_every_generation_and_the_seed_data(tmp_path, monkeypatch):
    (tmp_path / "pilot").mkdir()
    L.generate(range(5, 7), tmp_path / "pilot", 1, riders=3, size=24, iterations=20, window=15)
    seen = _folders_trained_on(tmp_path, monkeypatch, 3)
    assert seen == [str(tmp_path / "pilot")] + [str(tmp_path / f"gen_00{k}" / "games") for k in (1, 2, 3)]


def test_a_window_trains_on_the_last_generations_only(tmp_path, monkeypatch):
    (tmp_path / "pilot").mkdir()
    L.generate(range(5, 7), tmp_path / "pilot", 1, riders=3, size=24, iterations=20, window=15)
    seen = _folders_trained_on(tmp_path, monkeypatch, 3, train_generations=2)
    assert seen == [str(tmp_path / f"gen_00{k}" / "games") for k in (2, 3)]


@pytest.mark.parametrize("settings, expected", [(None, None), ({"opponents": 7}, None),
                                                ({"train_generations": 2}, 2)])
def test_the_training_window_comes_from_the_settings(tmp_path, settings, expected):
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.train_window(tmp_path) == expected



def test_the_head_to_head_gate_can_play_by_the_clock_in_a_mixed_field_until_all_are_sealed(tmp_path, monkeypatch):
    """The promotion test the tournament implies: 1 s per move (no pinned iterations), one tree per seat, a field
    of other agents, and the open game only (--stop-sealed)."""
    seen = []
    def run(cmd, env, **kwargs):
        seats = [s for s in cmd[cmd.index("tron.evaluate") + 1:] if ":" in s]
        seen.append((cmd, env, seats))
        games = int(cmd[cmd.index("--games") + 1])
        from pathlib import Path
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps({"lineup": seats, "results": [
            [{"rank": i + 1} for i in range(len(seats))] for _ in range(games)]}))
    monkeypatch.setattr(L.subprocess, "run", run)
    field = ["agents.mm_paranoid.play:play", "agents.greedy_space.play:play"]
    L.head_to_head("best.npz", "cand.npz", tmp_path, range(100, 104), size=24, pairs=2, field=field, iterations=10,
                   threads=1, puct=1.0, workers=1, opponents=7, clock=True, stop_sealed=True)
    for cmd, env, seats in seen:
        assert "MCTS_ITERATIONS" not in env and "MCTS_BUDGET_S" not in env and env["MCTS_THREADS"] == "1"
        assert "--stop-sealed" in cmd
        assert sorted(s for s in seats if not s.startswith("agents.mcts.")) == sorted(field)


@pytest.mark.parametrize("settings, gate, options", [
    ({"gate": {"pairs": 8, "field": 1}}, (8, 1), {}),
    ({"gate": {"pairs": 4, "field": ["agents.mm_paranoid.play:play"], "clock": True, "stop_sealed": True}},
     (4, ["agents.mm_paranoid.play:play"]), {"clock": True, "stop_sealed": True}),
])
def test_the_gate_settings_carry_the_clock_the_field_and_the_open_game(tmp_path, settings, gate, options):
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.gate_settings(tmp_path) == gate and L.gate_options(tmp_path) == options


def test_a_generation_passes_the_gate_options_to_the_head_to_head(tmp_path, monkeypatch):
    seen = {}
    def h2h(best, candidate, folder, seeds, size, pairs, field, *a, **k):
        seen.update(k)
        return {"mean": 0.5, "low": 0.1, "high": 0.9, "games": len(seeds)}
    monkeypatch.setattr(L, "head_to_head", h2h)
    L.run_generation(tmp_path, 1, best="", seed_data=[], head_to_head_gate=(4, 1),
                     gate_options={"clock": True, "stop_sealed": True}, **TINY)
    assert seen["clock"] and seen["stop_sealed"]


def _table(tmp_path, p=0.8, name="start.json"):
    from agents.mcts.train.table import write
    path = tmp_path / name
    write(np.full((2, 2, 5), p), path)
    return str(path)


def _start_net(tmp_path):
    net = str(tmp_path / "start.npz")
    L.T.export(L.T.Net(7, (16, 8), 1), 7, net)
    return net


def test_no_table_unless_the_settings_ask(tmp_path):
    assert L.straight_for(tmp_path, 1) == (None, 0.0)
    (tmp_path / "settings.json").write_text(json.dumps({"opponents": 7}))
    assert L.straight_for(tmp_path, 3) == (None, 0.0)


def test_a_fixed_table_is_every_generations_table(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"straight": "some/table.json", "wall_blind_share": 0.2}))
    assert L.straight_for(tmp_path, 1) == ("some/table.json", 0.2)
    assert L.straight_for(tmp_path, 4) == ("some/table.json", 0.2)


def test_a_refitted_table_comes_from_the_games_of_the_generation_before(tmp_path):
    from agents.mcts.standard import read_table
    from agents.mcts.train import table as TB
    start = _table(tmp_path, 0.8)
    (tmp_path / "settings.json").write_text(json.dumps({"straight": "refit", "straight_start": start}))
    assert L.straight_for(tmp_path, 1) == (start, 0.0)            # no games yet: the starting table
    L.generate(L.game_seeds(1, 2), tmp_path / "gen_001" / "games", 1, riders=3, size=24, iterations=20, window=15)
    path, _ = L.straight_for(tmp_path, 2)
    assert path == str(tmp_path / "gen_002" / "straight.json")
    fitted, decisions, games = TB.fit_folders([tmp_path / "gen_001" / "games"])
    np.testing.assert_allclose(read_table(path), fitted)
    about = json.loads((tmp_path / "gen_002" / "straight.json").read_text())
    assert about["games"] == 2 and about["decisions"] == decisions > 0
    before = (tmp_path / "gen_002" / "straight.json").stat().st_mtime_ns
    assert L.straight_for(tmp_path, 2)[0] == path                 # resumable: a table already fitted is kept
    assert (tmp_path / "gen_002" / "straight.json").stat().st_mtime_ns == before


def test_refitting_with_no_games_and_no_starting_table_is_refused(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"straight": "refit"}))
    with pytest.raises(ValueError, match="straight_start"):
        L.straight_for(tmp_path, 1)


def test_a_generation_plays_and_gates_with_its_table(tmp_path, monkeypatch):
    seen = {}
    def gate(*a, **k):
        seen.update(k)
        return {"mean": 0.0, "low": -1, "high": 1, "games": 2}
    monkeypatch.setattr(L, "gate", gate)
    table = _table(tmp_path)
    L.run_generation(tmp_path, 1, best=_start_net(tmp_path), seed_data=[], straight=table, wall_blind_share=1.0, **TINY)
    with np.load(next((tmp_path / "gen_001" / "games").glob("seed_*.npz"))) as d:
        assert str(d["straight"]) == table and str(d["straight_kind"]) == "wall_blind"
    assert seen["straight"] == table
    assert json.loads((tmp_path / "gen_001" / "gate.json").read_text())["straight"] == table


def test_without_a_net_a_generation_plays_without_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": 0.0, "low": -1, "high": 1, "games": 2})
    L.run_generation(tmp_path, 1, best="", seed_data=[], straight=_table(tmp_path), **TINY)
    with np.load(next((tmp_path / "gen_001" / "games").glob("seed_*.npz"))) as d:
        assert str(d["straight"]) == ""


def test_both_seats_of_the_head_to_head_search_with_the_table_and_without_counting(tmp_path, monkeypatch):
    envs = []
    fake = _fake_evaluate(True, [])
    def run(cmd, env, **kwargs):
        envs.append(env)
        fake(cmd, env, **kwargs)
    monkeypatch.setattr(L.subprocess, "run", run)
    L.head_to_head("best.npz", "cand.npz", tmp_path, range(4), size=24, pairs=1, field=1, iterations=10, threads=1,
                   puct=1.0, workers=1, straight="t.json")
    assert envs and all(e["MCTS_STRAIGHT"] == e["MCTS_STRAIGHT_B"] == "t.json" for e in envs)
    assert all(e["MCTS_COUNT"] == e["MCTS_COUNT_B"] == "" for e in envs)
    envs.clear()
    L.head_to_head("best.npz", "cand.npz", tmp_path, range(4), size=24, pairs=1, field=1, iterations=10, threads=1,
                   puct=1.0, workers=1)
    assert all(e["MCTS_STRAIGHT"] == e["MCTS_STRAIGHT_B"] == "" for e in envs)


@pytest.mark.parametrize("settings, expected", [
    (None, None),
    ({"gate": {"pairs": 8, "field": 1}}, None),
    ({"raw_check": {"iterations": 25, "games": 40}}, (25, 40)),
])
def test_the_low_search_check_comes_from_the_settings(tmp_path, settings, expected):
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.raw_check_settings(tmp_path) == expected


def test_the_low_search_check_is_recorded_and_decides_nothing(tmp_path, monkeypatch):
    calls = []
    def h2h(best, candidate, folder, seeds, size, pairs, field, iterations, threads, puct, workers, **k):
        calls.append((str(folder), list(seeds), pairs, field, iterations, k))
        raw = "raw" in str(folder)
        return {"mean": 5.0 if raw else -1.0, "low": 4.0 if raw else -2.0, "high": 6.0, "games": len(list(seeds))}
    monkeypatch.setattr(L, "head_to_head", h2h)
    best = _start_net(tmp_path)
    state = L.run_generation(tmp_path, 1, best=best, seed_data=[], head_to_head_gate=(2, 1), raw_check=(25, 6),
                             straight=_table(tmp_path), **TINY)
    raw = json.loads((tmp_path / "gen_001" / "raw.json").read_text())
    assert raw["iterations"] == 25 and raw["games"] == 6 and raw["mean"] == 5.0
    (folder, seeds, pairs, field, iterations, k), gate_call = calls
    assert folder.endswith("gen_001/raw") and seeds == list(L.raw_seeds(1, 6)) and (pairs, field, iterations) == (2, 1, 25)
    assert k["stop_sealed"] and k["straight"].endswith("start.json")
    assert not set(seeds) & set(gate_call[1])                      # its games are not the gate's
    assert state["best"] == best                                   # a raw gain does not promote: the gate said no


def test_no_low_search_check_without_a_best_net_or_without_the_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": 0.0, "low": -1, "high": 1, "games": 2})
    monkeypatch.setattr(L, "head_to_head", lambda *a, **k: pytest.fail("a low-search check ran"))
    L.run_generation(tmp_path / "a", 1, best="", seed_data=[], raw_check=(25, 6), **TINY)
    L.run_generation(tmp_path / "b", 1, best=_start_net(tmp_path), seed_data=[], **TINY)
    assert not (tmp_path / "a" / "gen_001" / "raw.json").exists() and not (tmp_path / "b" / "gen_001" / "raw.json").exists()


def test_two_generations_with_a_refitted_table_run_end_to_end_in_real_games(tmp_path):
    root = tmp_path / "loop"
    root.mkdir()
    (root / "settings.json").write_text(json.dumps({
        "straight": "refit", "straight_start": _table(tmp_path), "wall_blind_share": 0.5,
        "gate": {"pairs": 1, "field": 1, "stop_sealed": True}, "raw_check": {"iterations": 5, "games": 2}}))
    state = {"best": _start_net(tmp_path)}
    for g in (1, 2):
        straight, share = L.straight_for(root, g)
        state = L.run_generation(root, g, state["best"], [], straight=straight, wall_blind_share=share,
                                 head_to_head_gate=L.gate_settings(root), gate_options=L.gate_options(root),
                                 raw_check=L.raw_check_settings(root), **TINY)
        gen = root / f"gen_{g:03d}"
        assert all((gen / f).exists() for f in ("candidate.npz", "train.json", "raw.json", "gate.json"))
        with np.load(next((gen / "games").glob("seed_*.npz"))) as d:
            assert str(d["straight"]) == straight
    assert straight == str(root / "gen_002" / "straight.json")     # the second generation's table was refitted
    assert json.loads((root / "gen_002" / "gate.json").read_text())["games"] == TINY["eval_games"]


# --- the warm start: a candidate continues the best net ----------------------------------------------

@pytest.mark.parametrize("settings, expected", [(None, None), ({"opponents": 7}, None), ({"warm_start": 3e-4}, 3e-4)])
def test_the_warm_start_comes_from_the_settings(tmp_path, settings, expected):
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert L.warm_start(tmp_path) == expected


@pytest.mark.parametrize("best, warm_lr, expected", [("", 3e-4, {}), ("best.npz", None, {}),
                                                     ("best.npz", 3e-4, {"init": "best.npz", "lr": 3e-4})])
def test_a_warm_candidate_starts_from_the_best_net_and_only_then(tmp_path, monkeypatch, best, warm_lr, expected):
    seen = {}
    real = L.T.fit
    def fit(train, hidden, epochs, **kwargs):
        seen.update(kwargs)
        return real(train, hidden, epochs, policy_min_iterations=kwargs.get("policy_min_iterations", 0))
    monkeypatch.setattr(L.T, "fit", fit)
    monkeypatch.setattr(L, "gate", lambda *a, **k: {"mean": 0.0, "low": -1, "high": 1, "games": 2})
    monkeypatch.setattr(L, "generate", lambda seeds, shards, *a, **k: real_generate(seeds, shards))
    def real_generate(seeds, shards):
        from agents.mcts.train.generate import generate
        generate(seeds, shards, 1, riders=3, size=24, iterations=20, window=15)
    L.run_generation(tmp_path, 1, best=best, seed_data=[], warm_lr=warm_lr, **TINY)
    assert {k: v for k, v in seen.items() if k in ("init", "lr")} == expected
    report = json.loads((tmp_path / "gen_001" / "train.json").read_text())
    assert report["started_from"] == expected.get("init", "")


# --- the history table in the loop ---------------------------------------------------------------------

def test_the_history_table_comes_from_the_settings_and_is_refitted_on_the_last_generation(tmp_path):
    assert L.ladder_for(tmp_path, 1) is None
    (tmp_path / "settings.json").write_text(json.dumps({"ladder": "some/ladder.npz", "wall_blind_share": 0.2}))
    assert L.ladder_for(tmp_path, 3) == "some/ladder.npz" and L.wall_blind_share(tmp_path) == 0.2
    (tmp_path / "settings.json").write_text(json.dumps({"ladder": "refit"}))
    with pytest.raises(ValueError, match="ladder_start"):
        L.ladder_for(tmp_path, 1)
    (tmp_path / "settings.json").write_text(json.dumps({"ladder": "refit", "ladder_start": "start.npz",
                                                       "ladder_sides": True}))
    assert L.ladder_for(tmp_path, 1) == "start.npz"
    L.generate(range(2), tmp_path / "gen_001" / "games", 1, riders=4, size=24, iterations=10, window=7)
    path = L.ladder_for(tmp_path, 2)
    assert path == str(tmp_path / "gen_002" / "ladder.npz")
    from agents.mcts.standard import LADDER_SHAPE, read_ladder
    assert read_ladder(path).shape == LADDER_SHAPE
    (tmp_path / "settings.json").write_text(json.dumps({"ladder": "refit", "straight": "x.json"}))
    with pytest.raises(ValueError, match="not two"):
        L.ladder_for(tmp_path, 2)


def test_the_gate_gives_both_nets_the_history_table(tmp_path, monkeypatch):
    envs = []
    fake = _fake_evaluate(True, [])
    def run(cmd, env, **kwargs):
        envs.append(env)
        return fake(cmd, env, **kwargs)
    monkeypatch.setattr(L.subprocess, "run", run)
    L.head_to_head("best.npz", "cand.npz", tmp_path, range(2), size=24, pairs=1, field=0, iterations=10, threads=1,
                   puct=1.0, workers=1, ladder="h.npz")
    assert envs and all(e["MCTS_LADDER"] == "h.npz" and e["MCTS_LADDER_B"] == "h.npz" for e in envs)
    envs.clear()
    L.head_to_head("", "cand.npz", tmp_path, range(2), size=24, pairs=1, field=0, iterations=10, threads=1,
                   puct=1.0, workers=1, ladder="h.npz")
    assert all(e["MCTS_LADDER"] == "" and e["MCTS_LADDER_B"] == "h.npz" for e in envs)   # no net: no table


def test_other_agents_in_the_generated_games_come_from_the_settings(tmp_path, monkeypatch):
    assert L.others_settings(tmp_path) == ([], None)
    (tmp_path / "settings.json").write_text(json.dumps({"others": ["agents.mm_fill.play:play"] * 3,
                                                       "others_time": 0.25}))
    assert L.others_settings(tmp_path) == (["agents.mm_fill.play:play"] * 3, 0.25)
    seen = {}
    monkeypatch.setattr(L, "generate", lambda seeds, shards, *a, **k: seen.update(k) or (_ for _ in ()).throw(StopIteration))
    with pytest.raises(StopIteration):
        L.run_generation(tmp_path, 1, best="", seed_data=[], others=["x:y"], others_time=0.3, **TINY)
    assert seen["others"] == ["x:y"] and seen["others_time"] == 0.3
