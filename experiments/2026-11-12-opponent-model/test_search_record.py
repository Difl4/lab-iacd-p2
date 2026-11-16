"""The recorded search is the agent's search: same tree from the same seed, for each kind of opponent model."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_record as sr  # noqa: E402
from agents.mcts import play  # noqa: E402
from agents.mcts.optimized import nb_forest_search_net  # noqa: E402
from agents.mcts.standard import rider_tables  # noqa: E402
from tron.encoding import from_game  # noqa: E402
from tron.engine import TronGame  # noqa: E402


def position(turns=25, seed=7):
    game = TronGame(n_riders=17, size=128, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(turns):
        game.step({r.index: rng.choice(["forward"] * 6 + ["left", "right"]) for r in game.alive})
    assert len(game.alive) >= 10
    board, heads, heading, alive, _ = from_game(game)
    return sr.view(board.astype(np.int16), heads, heading, alive, int(np.flatnonzero(alive)[0]))


@pytest.mark.parametrize("model", ["radius7", "nearest2", "table", "rider tables"])
def test_the_recorded_tree_is_the_agents_tree(model):
    b, hs, hd, al, _ = position()
    crop, weights = play.load_net(str(sr.REPO / "agents" / "mcts" / "weights" / "net1.npz"))
    table = play.straight("MCTS_NET_B")
    prev = np.zeros(len(hs), np.int32)
    prev[1::2] = 1
    opponents, straight, pv = {"radius7": (7, None, None), "nearest2": (-2, None, None), "table": (0, table, prev),
                               "rider tables": (0, rider_tables(table, np.ones((len(hs), 2, 3)), 20.0), prev)}[model]
    seed = play._seed(hs, b)
    original = play.new_forest(1, 4096, seed)
    nb_forest_search_net(original, b, hs, hd, al, 0, 300, weights, crop, 1.0, opponents, None, straight, pv)
    copy = play.new_forest(1, 4096, seed)
    counts = np.zeros((len(hs), b.size), np.int32)
    sr.search_recorded(tuple(a[0] for a in copy), b, hs, hd, al, 0, 300, weights, crop, 1.0, opponents, straight, pv,
                       counts)
    for x, y in zip(original, copy):
        assert np.array_equal(x, y)
    assert counts[0].sum() >= 300                  # our rider moves at least once in every iteration
    assert counts[1:].sum() > 0                     # and the opponents are recorded too
