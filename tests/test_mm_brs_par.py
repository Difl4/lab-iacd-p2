"""agents/mm_brs_par returns the same move and value as agents/mm_brs_fast at every fixed depth of the iterative
deepening (the parallel branches only search with wider windows), and leaves the caller's board untouched."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_fast import search as fast
from agents.mm_brs_par import search as par
from tests.test_mm_brs_fast import positions, state_of


class MmBrsPar(unittest.TestCase):

    def check(self, cases, max_depth):
        compared = 0
        with mock.patch.object(fast.base, "deadline", np.inf):
            for k, (board, heads, heading, alive) in enumerate(cases):
                if not alive[0] or alive.sum() < 2:
                    continue
                state = state_of(board, heads, heading, alive)
                before = board.copy()
                fast.clear()
                par.clear()
                for depth in range(1, max_depth + 1):
                    with self.subTest(case=k, depth=depth):
                        expected = fast.search(state, depth)
                        got = par.search(state, depth)
                        self.assertEqual(got[0], expected[0])
                        self.assertEqual(got[1], expected[1])
                np.testing.assert_array_equal(board, before)
                compared += 1
        self.assertGreater(compared, 0)

    def test_same_search_as_mm_brs_fast_on_small_boards(self):
        self.check(positions(4, 12, 12, seed=100), max_depth=3)
        self.check(positions(6, 16, 8, seed=200), max_depth=3)
        self.check(positions(8, 20, 6, seed=300), max_depth=2)

    def test_same_search_on_the_tournament_board(self):
        self.check(positions(8, 128, 3, seed=400, max_turns=300), max_depth=2)

    def test_the_flag_stops_the_search(self):
        board, heads, heading, alive = positions(4, 12, 1, seed=500)[0]
        state = state_of(board, heads, heading, alive)
        par.clear()
        par._ctl[0] = 1
        with self.assertRaises(par.base.OutOfTime):
            par.search(state, 2)
        par.clear()


if __name__ == "__main__":
    unittest.main()
