"""student.Games.children: the child of the move actually played is the real next position seen from the root's
frame (dense one turn later with drift 1); the others differ, and an illegal move gives None."""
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


def test_played_child_is_the_next_position():
    import student as ST
    from tron.encoding import TURN
    ids = [p.stem for p in sorted((H / "rootcnn/games").glob("*.npz"))[:2]]
    G = ST.Games(H / "rootcnn/games", ids, facts=True, body="u4")
    rng = np.random.default_rng(0)
    checked = 0
    for k, g in enumerate(G.g):
        T = len(g["heads"]) - 1
        for _ in range(20):
            t = int(rng.integers(5, T - 1))
            alive = np.flatnonzero(g["alive"][t] & g["alive"][t + 1])
            if len(alive) == 0:
                continue
            i = int(rng.choice(alive))
            kids = G.children(k, t, i)
            m = [mm for mm in range(3) if (int(g["heading"][t, i]) + int(TURN[mm])) % 4 == int(g["heading"][t + 1, i])][0]
            assert kids[m] is not None
            assert np.array_equal(kids[m], G.dense(k, t + 1, i, 1))
            others = [x for mm, x in enumerate(kids) if mm != m and x is not None]
            assert all(not np.array_equal(x, kids[m]) for x in others)
            checked += 1
    assert checked >= 20
