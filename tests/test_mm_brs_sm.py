"""agents/mm_brs_sm: the matrix-game solver, and the simultaneous-move search against mm_brs_fast's paranoid one."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_fast import search as fast
from agents.mm_brs_sm import search as sm
from tests.test_mm_brs_fast import positions, state_of


def grid_value(m, step=0.01):
    """The game's value by brute force over a grid of the simplex (an oracle for small matrices)."""
    best = -np.inf
    for a in np.arange(0, 1 + 1e-9, step):
        for b in np.arange(0, 1 - a + 1e-9, step):
            q = np.array([a, b, 1 - a - b])[: m.shape[0]]
            if m.shape[0] < 3 and q[2:].sum() > 0:
                continue
            best = max(best, (q[: m.shape[0]] @ m).min())
    return best


class MatrixGame(unittest.TestCase):

    def test_matching_pennies_is_worth_zero_half_and_half(self):
        p = np.zeros(3)
        self.assertAlmostEqual(sm.nb_matrix_game(np.array([[1.0, -1.0], [-1.0, 1.0]]), 2, 2, p), 0.0)
        np.testing.assert_allclose(p[:2], [0.5, 0.5])

    def test_a_saddle_point_is_a_pure_move(self):
        p = np.zeros(3)
        m = np.array([[3.0, 5.0, 4.0], [1.0, 9.0, 0.0], [2.0, 2.0, 8.0]])
        self.assertAlmostEqual(sm.nb_matrix_game(m, 3, 3, p), 3.0)
        np.testing.assert_allclose(p, [1.0, 0.0, 0.0])

    def test_random_matrices_against_a_grid(self):
        rng = np.random.default_rng(5)
        for _ in range(150):
            cols = int(rng.integers(1, 10))
            m = rng.integers(-20, 20, (3, cols)).astype(float)
            p = np.zeros(3)
            v = sm.nb_matrix_game(m, 3, cols, p)
            self.assertAlmostEqual(p.sum(), 1.0)
            self.assertAlmostEqual((p @ m).min(), v, places=6)           # p guarantees v
            self.assertGreaterEqual(v + 1e-6, grid_value(m))              # and nothing on the grid does better
            self.assertGreaterEqual(v + 1e-6, m.min(axis=1).max())        # at least the best pure row


class SimultaneousSearch(unittest.TestCase):

    def cases(self):
        return [state_of(*p) for p in positions(4, 12, 6, seed=900)]

    def full(self, state):
        board, heads, heading, alive = state[:4]
        return state + (np.zeros(len(alive), np.int64),)

    def test_nash_at_the_root_is_worth_at_least_the_paranoid_value(self):
        """With the matrix only at the root, the cells are mm_brs_fast's subtrees; the paranoid value is the best
        pure row of that same matrix, so the game's value can only be higher."""
        with mock.patch.object(fast.base, "deadline", np.inf):
            for depth in (1, 2):
                for state in self.cases():
                    fast.clear()
                    _, paranoid = fast.search(state, depth)
                    _, nash = sm.search(self.full(state), depth, "nash", 1)
                    self.assertGreaterEqual(nash + 1e-6, paranoid)

    def test_both_modes_play_a_legal_move(self):
        with mock.patch.object(fast.base, "deadline", np.inf):
            for mode in ("nash", "table", "net"):
                for state in self.cases():
                    move, _ = sm.search(self.full(state), 2, mode)
                    self.assertIn(move, (0, 1, 2))

    def test_net_probabilities_are_mm_brs_opp_softmax_over_free_moves(self):
        from agents.mm_brs_opp import search as opp
        from tron.encoding import DC, DR, TURN
        win = np.zeros((3, 15, 15), np.uint8)
        for board, heads, heading, alive in (s[:4] for s in self.cases()):
            heads, heading, alive = heads.astype(np.int32), heading.astype(np.int8), alive.copy()
            for i in range(len(alive)):
                n = board.shape[0]
                free = np.array([board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                       (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)])
                p = sm._net_probs(board, heads, heading, alive, i, sm.OPP, win)
                self.assertTrue((p[~free] == 0).all())
                if free.sum() >= 2:
                    z = opp.predict_logits(board, heads, heading, alive, i, opp.WEIGHTS, win)[free]
                    np.testing.assert_allclose(p[free], np.exp(z - z.max()) / np.exp(z - z.max()).sum(), atol=1e-9)
                else:
                    self.assertEqual(p.sum(), free.sum())

    def test_out_of_time_raises(self):
        with mock.patch.object(fast.base, "deadline", 0.0):
            with self.assertRaises(fast.base.OutOfTime):
                sm.search(self.full(self.cases()[0]), 2, "nash")


if __name__ == "__main__":
    unittest.main()
