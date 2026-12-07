"""agents/mm_brs_opp: with the opponent model off it is mm_brs_fast's search exactly (mm_brs_value's with the
learned leaf on); the compiled net is the NumPy net it was trained as (opp_fit.py's forward on opp_data.py's inputs);
the predicted move is always free."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_fast import search as fast
from agents.mm_brs_opp import search as opp
from tests.test_mm_brs_fast import positions, state_of
from tron.encoding import DC, DR, TURN
from tron.optimized.features import CHANNELS, nb_rider_window


def reference_logits(board, heads, heading, alive, i, weights):
    """The net as opp_fit.py trains it: (window, free moves, free cells ahead / 9), standardised, then the MLP."""
    mu, sd, w1, b1, w2, b2, w3, b3 = weights
    n = board.shape[0]
    win = np.zeros((CHANNELS, opp.WINDOW, opp.WINDOW), np.uint8)
    nb_rider_window(board, heads, heading, alive, i, win)
    free = sum(board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                     (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3))
    ahead = 0
    while ahead < 9 and board[(heads[i, 0] + DR[heading[i]] * (ahead + 1)) % n,
                              (heads[i, 1] + DC[heading[i]] * (ahead + 1)) % n] == 0:
        ahead += 1
    x = (np.concatenate((win.ravel().astype(float), [free, ahead / 9])) - mu) / sd
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h2 @ w3 + b3


class MmBrsOpp(unittest.TestCase):

    def test_without_the_model_it_is_mm_brs_fast(self):
        compared = 0
        with mock.patch.object(fast.base, "deadline", np.inf):
            for cases, max_depth in ((positions(4, 12, 10, seed=100), 3), (positions(8, 128, 3, seed=300,
                                                                                    max_turns=60), 2)):
                for board, heads, heading, alive in cases:
                    if alive.sum() < 2:
                        continue
                    state = state_of(board, heads, heading, alive)
                    before = board.copy()
                    for depth in range(1, max_depth + 1):
                        with self.subTest(case=compared, depth=depth):
                            fast.clear()
                            expected = fast.search(state, depth)
                            opp.clear()
                            got = opp.search(state, depth, use=False)
                            self.assertEqual(got, expected)
                    np.testing.assert_array_equal(board, before)
                    compared += 1
        self.assertGreater(compared, 0)

    def test_with_the_learned_leaf_and_without_the_model_it_is_mm_brs_value(self):
        from agents.mm_brs_value import search as value
        compared = 0
        with mock.patch.object(fast.base, "deadline", np.inf), mock.patch.object(opp, "LEARNED", True), \
                mock.patch.object(opp, "VALUE", value.WEIGHTS):
            for board, heads, heading, alive in positions(4, 16, 6, seed=600):
                if alive.sum() < 2:
                    continue
                state = state_of(board, heads, heading, alive)
                for depth in (1, 2):
                    value.clear()
                    expected = value.search(state, depth)
                    opp.clear()
                    self.assertEqual(opp.search(state, depth, use=False), expected)
                compared += 1
        self.assertGreater(compared, 0)

    def test_the_compiled_net_is_the_trained_net(self):
        win = np.zeros((CHANNELS, opp.WINDOW, opp.WINDOW), np.uint8)
        seen = 0
        for board, heads, heading, alive in positions(8, 64, 10, seed=400):
            heads = heads.astype(np.int32)
            heading = heading.astype(np.int8)
            for i in np.flatnonzero(alive):
                got = opp.predict_logits(board, heads, heading, alive, i, opp.WEIGHTS, win)
                np.testing.assert_allclose(got, reference_logits(board, heads, heading, alive, i, opp.WEIGHTS),
                                           rtol=1e-9, atol=1e-9)
                seen += 1
        self.assertGreater(seen, 0)

    def test_the_predicted_move_is_free(self):
        win = np.zeros((CHANNELS, opp.WINDOW, opp.WINDOW), np.uint8)
        for board, heads, heading, alive in positions(8, 32, 20, seed=500):
            heads = heads.astype(np.int32)
            heading = heading.astype(np.int8)
            n = board.shape[0]
            for i in np.flatnonzero(alive):
                free = [board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                              (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)]
                m = opp.predicted_move(board, heads, heading, alive, i, opp.WEIGHTS, win)
                if any(free):
                    self.assertTrue(free[m])


if __name__ == "__main__":
    unittest.main()
