"""hardcases.py's cut-head scores and the top-2 screen on hand-made numbers (pytest test_hardcases.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hardcases import expected_lost, in_top_two  # noqa: E402


def test_expected_lost_sums_the_lost_channel_over_the_riders_own_cells():
    # 2 riders, cut horizons (10, 30, 100) -> channels (lost, line) x 3; a 4 x 4 board
    logits = np.full((2, 6, 4, 4), -30.0)                 # sigmoid 0 everywhere
    logits[0, 0, 0, :] = 30.0                             # rider 0, lost at 10: the top row, certain
    logits[0, 2, :, 0] = 0.0                              # rider 0, lost at 30: the left column, 0.5 each
    logits[1, 4, 3, 3] = 30.0                             # rider 1, lost at 100: one cell, but not its own
    logits[:, 1::2] = 30.0                                # the line channels say "everything": ignored
    owner = np.zeros((4, 4), np.int8)                     # rider 0 owns the top two rows, rider 1 the bottom two
    owner[2:] = 1
    lost = expected_lost(logits, owner, 2)
    assert lost.shape == (2, 3)
    assert lost[0] == pytest.approx([4.0, 1.0, 0.0])      # top row; two left cells of its rows at 0.5
    assert lost[1] == pytest.approx([0.0, 0.0, 1.0])      # (3, 3) is in its rows: one cell at 100


def test_in_top_two_keeps_an_escape_that_is_not_the_worst_move():
    assert in_top_two([3.0, 2.0, 1.0], escape=1)          # second
    assert in_top_two([3.0, 2.0, 1.0], escape=0)          # first
    assert not in_top_two([3.0, 2.0, 1.0], escape=2)      # strictly last: pruned
    assert in_top_two([2.0, 2.0, 1.0], escape=1)          # tied for first
    assert in_top_two([1.0, 1.0, 1.0], escape=2)          # all tied: nothing is pruned
    assert not in_top_two([2.0, 3.0, -1.0], escape=2)     # an illegal move (-1) is last
