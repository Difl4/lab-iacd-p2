"""Playing slow agents in the window: turn by turn, the agents thinking while the human does."""

import time

import pytest

from tron.engine import TronGame, ask_agent, think


def _raises(board, position, opponent_heads):
    raise RuntimeError("bug")


def _illegal(board, position, opponent_heads):
    return "backwards"


def _slow(board, position, opponent_heads):
    time.sleep(0.05)
    return "left"


def test_think_returns_none_for_what_the_tournament_counts_as_an_incident():
    observation = TronGame(2, 16, seed=1).observation(0)
    assert think(_raises, observation)[0] is None
    assert think(_illegal, observation)[0] is None
    assert think(_slow, observation, timeout=0.01)[0] is None
    assert think(_slow, observation, timeout=1.0)[0] == "left"


def test_ask_agent_still_plays_forward_and_counts_the_incident():
    game = TronGame(2, 16, seed=1)
    assert ask_agent(_raises, game, 0)[0] == "forward"
    assert game.riders[0].incidents == 1


@pytest.fixture
def headless(monkeypatch):
    pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")


def _until(condition, seconds=60):
    end = time.time() + seconds
    while not condition() and time.time() < end:
        time.sleep(0.02)
    return condition()


def test_turn_based_waits_for_the_human_then_plays_the_agents_moves(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["human", "agents.forward.play", "agents.forward.play", "--size", "32", "--seed", "5",
                                  "--turn-based", "--workers", "2", "--record-dir", str(tmp_path)]))
    try:
        app.started = True
        assert _until(lambda: app.agents_ready())                 # they think before the human has moved
        for _ in range(5):
            app.update(1.0)
        assert app.game.turn == 0                                 # nothing moves without the human
        app.handle_key(gui.pygame.K_w)
        assert _until(lambda: app.update(0.0) or app.game.turn == 1)
        assert app.record["moves"][0][1:] == "FF"                 # the agents' answers, from the workers
        assert (gui.R.replay(app.record).board == app.game.board).all()
    finally:
        app.close()


def test_a_slow_turn_is_followed_by_a_frame_not_by_catching_up(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.forward.play", "agents.forward.play", "--size", "32", "--seed", "5", "--speed", "15",
                                  "--record-dir", str(tmp_path)]))
    app.started = True
    app.update(10.0)                                              # ten seconds owed: 150 turns at speed 15
    assert app.game.turn == 1


def test_the_start_screen_says_which_rider_each_human_is(headless, tmp_path):
    from tron import gui
    app = gui.App(gui.parse_args(["agents.forward.play", "human", "--size", "32", "--record-dir", str(tmp_path)]))
    lines = app.start_lines()
    assert any("You are P2" in line and "WASD" in line and "orange" in line for line in lines)
    assert app.humans() == [1]
    app.draw()                                                    # the marker draws without error
