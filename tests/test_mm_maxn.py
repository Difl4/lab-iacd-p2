"""agents/mm_maxn: mm_table with max-n, each member of the team maximizing its own territory."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_maxn import search as maxn
from agents.mm_table import search as table
from tron.encoding import EAST, NORTH, WEST


def state(heads, heading, n=32):
    board = np.zeros((n, n), np.uint8)
    heads = np.array(heads, np.int32)
    for r, c in heads:
        board[r, c] = 1
    k = len(heads)
    return board, heads, np.array(heading, np.int8), np.ones(k, np.bool_), np.zeros(k, np.int64), k


class MaxN(unittest.TestCase):

    def setUp(self):
        maxn.stop = table.stop = time.perf_counter() + 60
        table.best_moves.clear()

    def test_no_head_on_fear(self):
        """Two heads a cell apart and we go forward: mm_table searches the opponent crashing into the cell between
        them, mm_maxn's opponent turns away, so we are alive in the line it picks."""
        s = state([[10, 10], [10, 12]], [EAST, WEST])
        self.assertLessEqual(table.min_value(s, 1, 0, -np.inf, np.inf, (0,)), 0)   # at best a draw
        moves = maxn.round_moves(s)
        moves[0] = 0
        v = maxn.turn(s, 1, moves, 1)
        self.assertGreater(v[0], -maxn.WIN)
        self.assertGreater(v[1], -maxn.WIN)

    def test_ties_go_against_us(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        leaves = iter([np.array([5, 3]), np.array([1, 3]), np.array([9, 2])])     # the member's moves, in order
        with mock.patch.object(maxn, "values", lambda st, d: next(leaves)):
            moves = maxn.round_moves(s)
            self.assertEqual(list(maxn.turn(s, 1, moves, 1)), [1, 3])

    def test_dead_and_last_alive(self):
        board, heads, heading, alive, prev, end = state([[10, 10], [20, 20], [5, 25]], [NORTH] * 3)
        alive[1] = False
        v = maxn.evaluate((board, heads, heading, alive, prev, end), 2)
        self.assertEqual(v[1], -maxn.WIN - 2)
        self.assertTrue(0 < v[0] < maxn.WIN and 0 < v[2] < maxn.WIN)
        alive[2] = False
        v = maxn.evaluate((board, heads, heading, alive, prev, end), 2)
        self.assertEqual(v[0], maxn.WIN + 2)

    def test_policy_plays_a_legal_move(self):
        board, heads, heading, alive, *_ = state([[10, 10], [10, 14], [20, 20], [2, 2]], [EAST, WEST, NORTH, EAST])
        self.assertIn(maxn.policy(board, heads, heading, alive, 0, 0.0), (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
