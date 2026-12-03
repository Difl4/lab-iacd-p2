"""agents/mm_brs_fair: W = 0 is agents/mm_brs_fast, and the bonus fades at the fair share."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_fair import search as fair
from agents.mm_brs_fast import search as fast
from tests.test_mm_brs_fast import positions, state_of
from tron.standard.features import territory_front


class MmBrsFair(unittest.TestCase):

    def test_without_the_bonus_it_is_mm_brs_fast(self):
        with mock.patch.object(fair.base, "deadline", np.inf):
            for case in positions(4, 16, 8, seed=800):
                state = state_of(*case)
                fair._bonus[:] = 0.0, 1.0
                results = []
                for module in (fast, fair):
                    module.clear()
                    results.append([module.search(state, d) for d in (1, 2)])
                self.assertEqual(*results)

    def test_the_leaf(self):
        faded = active = 0
        for case in positions(4, 16, 20, seed=900):
            board, heads, _, alive, _ = state_of(*case)
            counts, front = territory_front(board, heads, alive, 0)
            for share in (10.0, 400.0):
                got = fair._evaluate(board, heads, alive, len(alive), 0, np.zeros(2, np.int64), np.inf,
                                     np.array([2.0, share]))
                bonus = 2.0 * front * max(0.0, 1 - counts[0] / share)
                self.assertAlmostEqual(got, counts[0] - counts[1:].sum() + bonus)
                faded += counts[0] >= share
                active += bonus > 0
        self.assertGreater(faded, 0)
        self.assertGreater(active, 0)


if __name__ == "__main__":
    unittest.main()
