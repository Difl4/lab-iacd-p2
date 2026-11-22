"""branch.restart rebuilds a stored game at turn t exactly: the heads, headings and living riders the stored game
(rootcnn/games, built from the same archive game) has at t, and the board's filled cells."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
H = Path(os.path.expanduser("~/lab-iacd-data"))
pytestmark = pytest.mark.skipif(not (H / "rootcnn/games").exists(), reason="needs the stored games")


def test_restart_matches_the_stored_game():
    import branch as B
    from tron.encoding import from_game
    checked = 0
    for p in sorted((H / "rootcnn/games").glob("*.npz"))[:3]:
        d = np.load(p)
        for t in (0, 37, 211):
            if t >= len(d["alive"]) - 1:
                continue
            game, _ = B.restart(str(d["game"]), t)
            b, heads, heading, alive, _ = from_game(game)
            al = d["alive"][t]
            assert np.array_equal(alive, al)
            assert np.array_equal(heads[al], d["heads"][t][al]) and np.array_equal(heading[al], d["heading"][t][al])
            lg = d["laid"]
            assert np.array_equal(b != 0, (lg >= 0) & (lg <= t))
            checked += 1
    assert checked >= 6


def test_root_stats_match_the_search():
    import os
    os.environ["MCTS_THREADS"] = "1"
    os.environ["MCTS_ITERATIONS"] = "300"
    import branch as B
    from agents.mcts import play as P
    from agents.mcts.optimized import ITERATIONS
    from tron.engine import DIRECTIONS
    d = np.load(sorted((H / "rootcnn/games").glob("*.npz"))[0])
    t = 60
    al = np.flatnonzero(d["alive"][t])
    lg = d["laid"]
    board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
    pos = lambda j: (int(d["heads"][t, j, 0]), int(d["heads"][t, j, 1]), DIRECTIONS[int(d["heading"][t, j])])  # noqa: E731
    P._reuse["tree"] = None
    move = P.play(board, pos(al[0]), [pos(j) for j in al[1:]])
    st = B.root_stats(P._reuse["tree"])
    assert sum(st[:3]) == int(P._reuse["tree"][3][0][ITERATIONS])
    assert ("forward", "left", "right")[int(np.argmax(st[:3]))] == move
    assert all(0 <= q <= 1 for q, n in zip(st[3:], st[:3]) if n)
