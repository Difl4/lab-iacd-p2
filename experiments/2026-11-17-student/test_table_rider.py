"""table_rider: its choices follow its team's fitted rates, and two seats of one game keep their own teams."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))


def profile(p_straight, toward):
    return {"straight": np.full((2, 2, 5), p_straight), "toward": toward}


def test_rates_follow_the_profile():
    import table_rider as T
    rng = np.random.default_rng(0)
    board = np.zeros((32, 32), np.uint8)
    board[10:14, 20] = 1                                   # some room on the left, a wall on the right side
    k = 6000
    for p in (0.6, 0.95):
        straight = sum(T.choose(profile(p, 0.9), board, 16, 16, 0, 0, rng) == 0 for _ in range(k)) / k
        assert abs(straight - p) < 4 * np.sqrt(p * (1 - p) / k), (p, straight)
    side = np.zeros((32, 32), np.uint8)
    side[16, 16] = side[15, 16] = 1                        # the head; straight blocked: it must turn
    side[15, 17] = side[17, 17] = side[16, 18] = 1         # the right cell (16, 17) is a closed one-cell pocket
    picks = [T.choose(profile(0.5, 0.8), side, 16, 16, 0, 0, rng) for _ in range(k)]
    left = sum(m == 1 for m in picks) / k
    assert abs(left - 0.8) < 4 * np.sqrt(0.16 / k), left


def test_two_seats_keep_their_teams():
    import table_rider as T
    T._seats.clear()
    T._seats[(5, 5)] = ("A", 0)
    T._seats[(20, 20)] = ("B", 1)
    T._profiles[str(T.DEFAULT)] = {"A": profile(1.0, 0.5), "B": profile(1.0, 0.5)}
    import os
    os.environ.pop("TABLE_RIDER_PROFILES", None)
    board = np.zeros((32, 32), np.int64)
    board[5, 5] = board[20, 20] = 1
    board[4, 5] = board[19, 20] = 1                        # their heads, one step north of where they came from
    board[0, 0] = board[31, 31] = board[2, 2] = 1          # more cells than heads: not a first turn
    T.play(board, (4, 5, "north"), [(19, 20, "north")])
    T.play(board, (19, 20, "north"), [(4, 5, "north")])
    teams = {v[0] for v in T._seats.values()}
    assert teams == {"A", "B"}
