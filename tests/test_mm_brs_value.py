"""agents/mm_brs_value: the search of agents/mm_brs (and so of mm_brs_fast) with the learned leaf in place of
territory, and the leaf is agents.mcts.value.learned_value on the root's scale."""

import unittest
from unittest import mock

import numpy as np

from agents.mcts.value import learned_value
from agents.mm_brs import search as brs
from agents.mm_brs_value import search as value
from tests.test_mm_brs_fast import positions, state_of


def learned_evaluate(state, depth):
    """agents/mm_paranoid_all's evaluate with the learned leaf: what mm_brs_value should compute."""
    board, heads, _, alive, others = state
    if not alive[0]:
        return 0 if not alive[1:].any() else -brs.base.WIN - depth
    if not alive[1:].any():
        return brs.base.WIN + depth
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    return learned_value(board, all_heads, all_alive, 0, len(all_alive), value.WEIGHTS)


class MmBrsValue(unittest.TestCase):

    def check(self, cases, max_depth):
        compared = 0
        with mock.patch.object(brs.base, "deadline", np.inf), \
                mock.patch.object(brs.base, "evaluate", learned_evaluate):
            for k, (board, heads, heading, alive) in enumerate(cases):
                if not alive[0] or alive.sum() < 2:
                    continue
                state = state_of(board, heads, heading, alive)
                before = board.copy()
                brs.best_moves.clear()
                value.clear()
                for depth in range(1, max_depth + 1):
                    with self.subTest(case=k, depth=depth):
                        expected = brs.search(state, depth)
                        got = value.search(state, depth)
                        self.assertEqual(got[0], expected[0])
                        self.assertAlmostEqual(got[1], expected[1], places=12)
                np.testing.assert_array_equal(board, before)
                compared += 1
        self.assertGreater(compared, 0)

    def test_same_search_as_mm_brs_with_the_learned_leaf(self):
        self.check(positions(4, 12, 12, seed=100), max_depth=3)
        self.check(positions(6, 16, 8, seed=200), max_depth=2)
        self.check(positions(8, 128, 3, seed=300, max_turns=60), max_depth=2)

    def test_the_leaf_is_a_place(self):
        seen = 0
        for case in positions(6, 32, 20, seed=400):
            state = state_of(*case)
            if not state[3][1:].any():
                continue
            v = learned_evaluate(state, 0)
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
            seen += 1
        self.assertGreater(seen, 0)

    def test_the_leaf_window_is_the_rider_window(self):
        from tron.optimized.features import CHANNELS, nb_rider_window
        k = value.WINDOW
        for case in positions(6, 32, 15, seed=500):
            board, heads, heading, alive = case
            for me in np.flatnonzero(alive):
                a = np.zeros((CHANNELS, k, k), np.uint8)
                b = np.zeros((CHANNELS, k, k), np.uint8)
                nb_rider_window(board, heads.astype(np.int32), heading, alive, me, a)
                value.leaf_window(board, heads.astype(np.int32), heading, alive, me, b)
                np.testing.assert_array_equal(a, b)

    def test_a_window_net_with_a_blind_window_searches_as_its_basic_net(self):
        from agents.mcts.value import BASIC
        from tron.optimized.features import CHANNELS
        extra = CHANNELS * value.WINDOW ** 2
        mu, sd, w1, *rest = value.WEIGHTS
        wide = (np.concatenate((mu, np.zeros(extra))), np.concatenate((sd, np.ones(extra))),
                np.vstack((w1, np.zeros((extra, w1.shape[1]), w1.dtype))), *rest)
        self.assertEqual(wide[0].shape[0], BASIC + extra)
        with mock.patch.object(value.base, "deadline", np.inf):
            for case in positions(4, 16, 6, seed=600):
                state = state_of(*case)
                got = []
                for w in (value.WEIGHTS, wide):
                    value.clear()
                    got.append([value.search(state, d, w) for d in (1, 2)])
                self.assertEqual(got[0], got[1])


if __name__ == "__main__":
    unittest.main()
