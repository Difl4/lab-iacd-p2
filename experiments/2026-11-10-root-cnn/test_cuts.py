"""cuts.py on hand-made boards with known answers.

    python -m pytest test_cuts.py
"""

import numpy as np

from cuts import splits


def walk(n, cells):
    """One rider laying `cells` in order, one per turn, on an empty n x n torus."""
    laid = np.full((n, n), -1, np.int16)
    who = np.full((n, n), -1, np.int8)
    heads = np.zeros((len(cells) + 1, 1, 2), np.int16)
    for t, (r, c) in enumerate(cells):
        laid[r, c], who[r, c] = t, 0
        heads[t:, 0] = (r, c)
    return laid, who, heads, np.ones((len(cells) + 1, 1), np.bool_)


def ring():
    """The border of a 5 x 5 square from its top-left corner, clockwise: 16 cells around 9."""
    return ([(2, c) for c in range(2, 7)] + [(r, 6) for r in range(3, 7)] + [(6, c) for c in range(5, 1, -1)]
            + [(r, 2) for r in range(5, 2, -1)])


def test_a_loop_closing_on_itself():
    events = list(splits(*walk(16, ring()), min_width_severed=1))
    assert len(events) == 1
    ev = events[0]
    assert ev["t"] == 15 and ev["sizes"] == [256 - 16 - 9, 9] and ev["severed"] == 9
    assert ev["old"] == 256 - 15
    assert ev["barrier"] == 16                              # corners included: they touch both pieces by a corner
    assert ev["fresh"] == {1: 1, 10: 10, 30: 16, 100: 16}
    assert ev["drawers"][10] == 1
    # ten turns earlier the top side and one cell of the right side stand: the inside is open through the other 8
    # cells that are not corners, one route each
    assert ev["width"] == {1: 1, 10: 8, 30: 12, 100: 12}
    assert ev["straddlers"] == [{"rider": 0, "closed_it": True, "entered": -1}]


def test_a_line_across_a_room_with_doors_is_not_a_split():
    """Tiago's sketch: a room whose walls leave doors, crossed from wall to wall. The two halves stay joined
    through the outside, so nothing splits: a segmentation, which this label does not see until a piece closes."""
    n = 16
    wall = [(3, c) for c in (3, 4, 5, 9, 10, 11)] + [(11, c) for c in (3, 4, 5, 9, 10, 11)] \
        + [(r, 3) for r in (4, 5, 9, 10)] + [(r, 11) for r in (4, 5, 9, 10)]
    line = [(r, 7) for r in range(3, 12)]
    laid, who, heads, alive = walk(n, wall + line)
    assert list(splits(laid, who, heads, alive)) == []
