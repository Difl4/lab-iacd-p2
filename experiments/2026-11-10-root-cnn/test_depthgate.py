"""depthgate.py's line splice and its tally on hand-made rows (pytest test_depthgate.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depthgate import spliced, tally  # noqa: E402


def test_a_spliced_line_keeps_the_game_before_the_turn_and_follows_the_stored_line_after():
    game = np.array([[0, 1], [2, 2], [1, 1], [0, 0]])
    out = spliced(game, 2, ["RL", "-F", "LR"])
    assert out.tolist() == [[0, 1], [2, 2], [2, 1], [0, 0], [1, 2]]       # a dead rider's '-' moves as forward


def row(before_seal, played, escapes, depth="5"):
    return dict(before_seal=before_seal, depths={depth: dict(played=dict(s=played), escape=[dict(s=e) for e in escapes])})


def test_the_tally_compares_the_mean_escape_line_to_the_played_one_and_counts_a_tie_as_half():
    rows = [row(20, 10, [12, 14]),          # higher on the escape lines
            row(20, 10, [8, 12]),           # mean 10: a tie
            row(20, 10, [3]),               # lower
            row(5, 10, [99]),               # the seal has closed by depth 5: not counted
            dict(before_seal=20, depths={})]  # no position that deep: not counted
    got = tally(rows, 5)["s"]
    assert (got["above"], got["of"]) == (1.5, 3)
    assert got["rate"] == 0.5


def test_the_tally_of_a_depth_nothing_reaches_is_empty():
    assert tally([row(3, 1, [2])], 5) == {}
