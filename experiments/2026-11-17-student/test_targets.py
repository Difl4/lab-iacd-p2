"""The horizon value targets on hand-made games.

    python -m pytest test_targets.py -q
"""
import numpy as np

from targets import death_turns, place_at


def game():
    """4 riders, 41 turns: rider 0 dies at turn 5, rider 1 at 30, riders 2 and 3 live to the end; on the map at 40
    rider 2 holds 10 cells and rider 3 holds 5."""
    alive = np.ones((41, 4), bool)
    alive[5:, 0] = False
    alive[30:, 1] = False
    vor = np.full((5, 4, 8), -1, np.int8)
    vor[4].ravel()[:10] = 2
    vor[4].ravel()[10:15] = 3
    return alive, vor


def test_death_turns():
    alive, _ = game()
    assert death_turns(alive).tolist() == [5, 30, 41, 41]


def test_places_at_a_horizon():
    alive, vor = game()
    d = death_turns(alive)
    p = place_at(alive, vor, d, 0, 100)                 # judged at the end: 0 first out, then 1, then 3, then 2
    assert p.tolist() == [0.0, 1 / 3, 1.0, 2 / 3]
    p = place_at(alive, vor, d, 0, 3)                   # judged at turn 3: nobody dead, no cells on map 0: all tied
    assert np.allclose(p, 0.5)
    p = place_at(alive, vor, d, 10, 100)                # rider 0 is not alive at 10: no place
    assert np.isnan(p[0]) and p[1:].tolist() == [0.0, 1.0, 0.5]


def test_a_rider_alone_gets_one_half():
    alive = np.zeros((3, 2), bool); alive[:, 0] = True
    p = place_at(alive, np.full((1, 2, 2), -1, np.int8), death_turns(alive), 0, 100)
    assert p[0] == 0.5 and np.isnan(p[1])
