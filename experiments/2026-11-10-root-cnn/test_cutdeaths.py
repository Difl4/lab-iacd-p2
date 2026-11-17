"""cutdeaths.py's rows on a hand-made game (pytest test_cutdeaths.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutdeaths import death_rows  # noqa: E402


def test_dead_or_without_cells_thirty_turns_later_is_a_death():
    alive = np.ones((61, 3), np.bool_)
    alive[41:, 1] = False                                   # rider 1 dies at turn 41
    vor = np.full((7, 4, 4), -1, np.int8)                   # every 10 turns
    vor[:, 0] = 0                                           # rider 0 keeps a row
    vor[:3, 1] = 1                                          # rider 1 has a row until turn 29
    vor[:, 2] = 2                                           # rider 2 keeps a row, dead or not
    vor[:, 3] = 2
    g = dict(alive=alive, vor=vor)
    w = [dict(game=7, t=0, k=30, rider=0, case=False, race=0.0, territory=0.1, net=0.2, **{"net cut head": 1.0}),
         dict(game=7, t=0, k=30, rider=1, case=True, race=1.0, territory=0.3, net=0.4, **{"net cut head": 3.0}),
         dict(game=7, t=0, k=30, rider=2, case=False, race=0.0, territory=0.1, net=0.2, **{"net cut head": 0.5}),
         dict(game=7, t=20, k=30, rider=1, case=False, race=0.0, territory=0.1, net=0.2, **{"net cut head": 0.5}),
         dict(game=7, t=0, k=10, rider=1, case=True, race=1.0, territory=0.3, net=0.4, **{"net cut head": 3.0})]
    rows = death_rows(w, {7: g}, "net")
    assert [(r["t"], r["rider"], r["dead"]) for r in rows] == [(0, 0, False), (0, 1, True), (0, 2, False), (20, 1, True)]
    assert rows[1]["cells"] == 4 and rows[1]["predicted 30"] == 4 * (1 - 0.4) and rows[1]["cut head"] == 3.0
    assert rows[3]["cells"] == 4                             # rider 1 at turn 20: still has its row, dead by 50
