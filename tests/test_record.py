"""Recorded games: the seed and every turn's moves are enough to rebuild any turn of the game exactly."""

import numpy as np
import pytest

from tron import record as R
from tron.engine import TronGame


def _played(seed=4, riders=4, size=24, turns=None, bad_turn=None):
    """A game of random legal-looking moves, recorded turn by turn."""
    rng = np.random.default_rng(seed)
    rec = R.new_record(["human", "agents.a", "agents.b", "agents.c"][:riders], size, 2000, seed)
    game = TronGame(n_riders=riders, size=size, max_turns=2000, seed=seed)
    while not game.over and (turns is None or game.turn < turns):
        moves = {r.index: ("forward", "left", "right")[int(rng.integers(0, 3))] for r in game.alive}
        if bad_turn is not None and game.turn == bad_turn:
            moves[game.alive[0].index] = None                       # an agent that returned nothing
        R.add_turn(rec, moves, len(game.riders))
        game.step(moves)
    R.finish(rec, game)
    return rec, game


def test_a_replay_rebuilds_the_final_position_and_ranking():
    rec, game = _played()
    again = R.replay(rec)
    np.testing.assert_array_equal(again.board, game.board)
    np.testing.assert_array_equal(again.owner, game.owner)
    assert [(r.index, rank) for r, rank in again.ranking()] == [(r.index, rank) for r, rank in game.ranking()]
    assert rec["ranking"] == [[r.index, rank] for r, rank in game.ranking()]


def test_a_replay_stops_at_any_turn():
    rec, game = _played()
    middle = game.turn // 2
    early, _ = _played(turns=middle)
    again = R.replay(rec, middle)
    assert again.turn == middle
    np.testing.assert_array_equal(again.board, R.replay(early).board)


def test_an_illegal_move_replays_as_the_same_incident():
    rec, game = _played(bad_turn=3)
    again = R.replay(rec)
    assert [r.incidents for r in again.riders] == [r.incidents for r in game.riders]
    assert sum(r.incidents for r in game.riders) == 1


def test_a_saved_record_loads_back_equal(tmp_path):
    rec, _ = _played()
    path = R.save(rec, tmp_path)
    assert path.parent == tmp_path and path.suffix == ".json"
    assert R.load(path) == rec


def test_an_unfinished_game_is_saved_as_unfinished(tmp_path):
    rec, game = _played(turns=5)
    assert not game.over and rec["finished"] is False
    assert R.replay(R.load(R.save(rec, tmp_path))).turn == 5


def test_territories_count_the_cells_each_rider_reaches_first():
    rec, _ = _played(turns=3)
    game = R.replay(rec)
    cells = R.territories(game)
    assert len(cells) == len(game.riders) and sum(cells) <= int((game.board == 0).sum())
    assert all(c == 0 for c, r in zip(cells, game.riders) if not r.alive)


def test_the_observation_at_a_turn_is_what_play_received():
    rec, _ = _played(turns=6)
    board, position, heads = R.observation_at(rec, 6, 1)
    game = R.replay(rec, 6)
    expected = game.observation(1)
    np.testing.assert_array_equal(board, expected[0])
    assert position == expected[1] and heads == expected[2]


def test_a_record_names_who_sat_where():
    rec, _ = _played()
    assert rec["players"] == ["human", "agents.a", "agents.b", "agents.c"] and rec["seed"] == 4


@pytest.fixture
def headless(monkeypatch):
    pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")


def test_the_window_saves_every_finished_game(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.safe_random.play", "agents.forward.play", "--size", "16", "--seed", "9",
                                  "--record-dir", str(tmp_path)]))
    app.started = True
    while not app.game.over:
        app.tick()
    app.draw()
    saved = sorted(tmp_path.glob("*.json"))
    assert len(saved) == 1
    rec = R.load(saved[0])
    assert rec["finished"] and rec["players"] == ["agents.safe_random.play", "agents.forward.play"]
    np.testing.assert_array_equal(R.replay(rec).board, app.game.board)


def test_a_game_left_midway_is_saved_too(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.forward.play", "agents.forward.play", "--size", "32", "--seed", "3",
                                  "--record-dir", str(tmp_path)]))
    app.started = True
    app.tick()
    app.handle_key(gui.pygame.K_ESCAPE)
    rec = R.load(next(tmp_path.glob("*.json")))
    assert rec["finished"] is False and len(rec["moves"]) == 1


def test_without_a_seed_the_window_picks_one_so_the_game_can_be_replayed(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.forward.play", "agents.forward.play", "--size", "32",
                                  "--record-dir", str(tmp_path)]))
    assert app.record["seed"] is not None


def test_the_replay_window_steps_both_ways(headless, tmp_path):
    from tron import gui
    rec, game = _played()
    path = R.save(rec, tmp_path)
    app = gui.App(gui.parse_args(["--replay", str(path)]))
    assert app.game.turn == 0
    app.handle_key(gui.pygame.K_END)
    np.testing.assert_array_equal(app.game.board, game.board)
    app.handle_key(gui.pygame.K_LEFT)
    assert app.game.turn == game.turn - 1
    app.handle_key(gui.pygame.K_RIGHT)
    np.testing.assert_array_equal(app.game.board, game.board)
    app.draw()


def test_the_overlay_can_be_hidden(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.forward.play", "agents.forward.play", "--size", "16",
                                  "--record-dir", str(tmp_path)]))
    shown = app.overlay
    app.handle_key(gui.pygame.K_h)
    assert app.overlay is not shown


def test_without_a_cell_size_the_board_fits_the_screen(headless):
    from tron import gui
    assert gui.fit_cell(64, screen=(1920, 1080)) == (1080 - gui.HEADER - gui.MARGIN) // 64
    assert gui.fit_cell(128, screen=(1366, 768)) >= 2
