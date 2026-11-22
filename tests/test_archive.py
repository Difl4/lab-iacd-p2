"""The game archive: an id that is the game, one index row per game, copies collapsing onto one row."""

from pathlib import Path

import numpy as np
import pytest

from tron import archive
from tron.engine import TronGame


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    monkeypatch.setenv("TRON_ARCHIVE", str(tmp_path / "games"))
    return tmp_path / "games"


def _moves(seed, riders=5, turns=30):
    return np.random.default_rng(seed).integers(0, 3, (turns, riders)).astype(np.int8)


def test_the_id_is_the_game_not_the_file():
    starts = archive.starts_from_seed(7, 5, 32)
    m = _moves(7)
    assert archive.game_id(32, starts, m) == archive.game_id(32, starts.copy(), m.copy())
    other = m.copy()
    other[-1, 0] = (other[-1, 0] + 1) % 3
    assert archive.game_id(32, starts, m) != archive.game_id(32, starts, other)      # same seed, other moves
    assert archive.game_id(32, starts, m) != archive.game_id(64, starts, m)
    walls = np.zeros((32, 32), bool)
    walls[3, 3] = True
    assert archive.game_id(32, starts, m) != archive.game_id(32, starts, m, obstacles=walls)
    assert archive.game_id(32, starts, m) == archive.game_id(32, starts, m, obstacles=np.zeros((32, 32), bool))


def test_moves_after_a_riders_death_do_not_change_the_id():
    starts = archive.starts_from_seed(3, 4, 16)
    m = _moves(3, riders=4)
    deaths = [10, -1, -1, 20]
    a, b = m.copy(), m.copy()
    b[10:, 0] = (b[10:, 0] + 1) % 3                    # whatever a file recorded for a dead rider
    assert archive.game_id(16, starts, archive.canonical_moves(a, deaths)) == \
        archive.game_id(16, starts, archive.canonical_moves(b, deaths))


def test_seeded_starts_are_the_engines():
    game = TronGame(n_riders=6, size=64, seed=11)
    starts = archive.starts_from_seed(11, 6, 64)
    heading = {"north": 0, "east": 1, "south": 2, "west": 3}
    assert starts.tolist() == [[r.row, r.col, heading[r.direction]] for r in game.riders]


def test_a_game_added_twice_is_one_row_with_both_sources(scratch):
    starts = archive.starts_from_seed(5, 4, 16)
    m = _moves(5, riders=4)
    first = archive.add(16, starts, m, source="loop/gen_001", seed=5, ranks=[1, 2, 3, 4])
    again = archive.add(16, starts, m, source="laptop copy", seed=5, ranks=[1, 2, 3, 4])
    assert first == again
    rows = archive.index()
    assert len(rows) == 1 and rows[0]["source"] == "loop/gen_001" and rows[0]["also"] == ["laptop copy"]
    game = archive.load(first)
    assert np.array_equal(game["moves"], m) and np.array_equal(game["starts"], starts)


def test_query_by_any_field(scratch):
    for seed, source, size in ((1, "a", 16), (2, "a", 32), (3, "b", 16)):
        archive.add(size, archive.starts_from_seed(seed, 4, size), _moves(seed, riders=4), source=source, seed=seed)
    assert sorted(r["seed"] for r in archive.query(source="a")) == [1, 2]
    assert sorted(r["seed"] for r in archive.query(size=16)) == [1, 3]
    assert [r["seed"] for r in archive.query(source="a", size=16)] == [1]


def test_obstacles_round_trip(scratch):
    walls = np.zeros((16, 16), bool)
    walls[0, :5] = True
    starts = archive.starts_from_seed(9, 4, 16)
    gid = archive.add(16, starts, _moves(9, riders=4), source="obstacles", seed=9, obstacles=walls)
    assert np.array_equal(archive.load(gid)["obstacles"], walls)


def test_a_paired_seat_is_named_by_its_entry_and_an_experiment_seat_by_its_function():
    """data/import_games.py: seats of one experiment's module (several functions) keep apart, and apart from main's."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("import_games", Path(__file__).resolve().parents[1] / "data" / "import_games.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.seat_name("agents.mcts.play:play_b") == "play_b"
    assert m.seat_name("agents.greedy_space.play:play") == "greedy_space"
    assert m.seat_name("experiments.2026-11-20-root-prior.agent:play_k05") == "agent:play_k05"
    assert m.seat_name("experiments.2026-11-20-root-prior.agent:play") == "agent:play"     # not main's "play"
