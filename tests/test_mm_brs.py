"""agents/mm_brs: tests for Best-Reply Search until sealed off, then the endgame fill."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_brs import search as brs
from tron.encoding import NORTH, RIGHT


def comb():
    """Sealed off at (8, 8), heading north into a wall."""
    board = np.ones((16, 16), np.uint8)
    board[8, 1:8] = 0
    for c in (1, 3, 5):
        board[5:8, c] = 0
    board[8:10, 9:15] = 0
    board[1:4, 10:15] = 0
    heads = np.array([[8, 8], [2, 12]], np.int32)
    return board, heads, np.array([NORTH, NORTH], np.int8), np.ones(2, np.bool_)


class MmBrs(unittest.TestCase):

    def test_min_node_checks_every_opponent_against_safe_defaults(self):
        """Each opponent gets three replies; the others use their safe default moves."""
        board = np.zeros((16, 16), dtype=np.uint8)
        heads = np.array([[8, 8], [8, 10], [8, 5]], dtype=np.int32)
        heading = np.array([NORTH, NORTH, NORTH], dtype=np.int8)
        alive = np.ones(3, dtype=np.bool_)
        state = (board, heads, heading, alive, np.zeros((0, 2), dtype=np.int32))

        with mock.patch.dict(brs.best_moves, clear=True), \
                mock.patch.object(brs, "first_safe_move", side_effect=[1, 2]), \
                mock.patch.object(brs.base, "result", side_effect=lambda _, moves: list(moves)) as result, \
                mock.patch.object(brs, "max_value", side_effect=lambda child, *_: -sum(child[1:])):
            value = brs.min_value(state, depth=1, my_move=0, alpha=-np.inf, beta=np.inf, path=())

        self.assertEqual(value, -4)
        self.assertEqual(
            [call.args[1] for call in result.call_args_list],
            [
                [0, 0, 2], [0, 1, 2], [0, 2, 2],
                [0, 1, 0], [0, 1, 1], [0, 1, 2],
            ],
        )

    def test_policy_searches_all_living_opponents_by_proximity(self):
        board = np.zeros((16, 16), dtype=np.uint8)
        heads = np.array([[8, 8], [1, 1], [3, 5], [12, 14]], dtype=np.int32)
        heading = np.full(4, NORTH, dtype=np.int8)
        alive = np.ones(4, dtype=np.bool_)
        searched_states = []

        def fake_search(state, depth):
            searched_states.append(state)
            return 0, 0

        with mock.patch.object(brs, "nb_isolated", return_value=False), \
                mock.patch.object(brs, "first_safe_move", return_value=0), \
                mock.patch.object(brs.base, "MAX_DEPTH", 1), \
                mock.patch.object(brs, "search", side_effect=fake_search):
            brs.policy(board, heads, heading, alive, 0, 0.0)

        self.assertEqual(len(searched_states), 1)
        state = searched_states[0]
        self.assertEqual(len(state[3]), int(alive.sum()))
        np.testing.assert_array_equal(state[1], heads[[0, 2, 3, 1]])
        self.assertEqual(state[4].shape, (0, 2))

    def test_sealed_off_it_fills_the_room_it_can_use(self):
        """Quando isolado, desativa a pesquisa BRS e executa o enchimento ideal (como no mm_fill)."""
        board, heads, heading, alive = comb()
        brs.policy(board, heads, heading, alive, 0, 0.0)
        start = time.perf_counter()
        self.assertEqual(brs.policy(board, heads, heading, alive, 0, 0.0), RIGHT)
        self.assertLess(time.perf_counter() - start, 0.05)


if __name__ == "__main__":
    unittest.main()