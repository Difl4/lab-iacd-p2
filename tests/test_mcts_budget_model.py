"""MCTS_BUDGET_MODEL: the pinned iterations per tree drawn per move from a model of the tournament's budget (filled
cells, riders alive, a spread), the same draw for every seat in a turn (experiments/2026-11-20-root-prior)."""
import json

import numpy as np

from agents.mcts import play as P
from tron.encoding import from_protocol
from tron.engine import TronGame


def _model(tmp_path, sd=0.2, scale=1.0):
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"fill_knots": [0.0, 0.5, 1.0], "log_iters": [np.log(200), np.log(400), np.log(800)],
                                "alive_coef": 0.0, "sd": sd, "scale": scale}))
    return path


def test_the_pinned_search_runs_the_models_draw(monkeypatch, tmp_path):
    monkeypatch.setenv("MCTS_BUDGET_MODEL", str(_model(tmp_path, sd=0.0)))
    monkeypatch.setenv("MCTS_THREADS", "2")
    monkeypatch.delenv("MCTS_ITERATIONS", raising=False)
    game = TronGame(16, 128, seed=61)
    P.play(*game.observation(0))
    assert np.all(P._forest["trees"][1][:, 0] == 200)              # empty board: the first knot, both trees


def test_every_seat_in_a_turn_gets_the_same_draw_and_turns_differ(monkeypatch, tmp_path):
    monkeypatch.setenv("MCTS_BUDGET_MODEL", str(_model(tmp_path, sd=0.3, scale=2.0)))
    game = TronGame(16, 128, seed=62)
    draws = []
    for _ in range(4):
        per_seat = {P.budget_draw(*from_protocol(*game.observation(i))[:4]) for i in range(5)}
        assert len(per_seat) == 1
        draws.append(per_seat.pop())
        game.step({r.index: "forward" for r in game.alive})
    assert len(set(draws)) == 4 and all(160 < d < 990 for d in draws)   # 2 x 200 (fill ~0) x exp(+-3 sd)
