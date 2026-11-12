"""agents/mm_fill: agents/mm_paranoid_all until we are sealed off, then the endgame fill, at once."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_fill import search as fill
from agents.mm_paranoid_all import search as paranoid_all
from tests.test_agent_contract import boards
from tron.encoding import LEFT, NORTH, RIGHT, from_game
from tron.optimized.fill import nb_isolated


def comb():
    """Sealed off at (8, 8), heading north into a wall. West: a corridor with three dead-end teeth, 16 cells of
    which a path enters 10. East: a 2x6 room, all 12 enterable. The only opponent is in a pocket of its own."""
    board = np.ones((16, 16), np.uint8)
    board[8, 1:8] = 0
    for c in (1, 3, 5):
        board[5:8, c] = 0
    board[8:10, 9:15] = 0
    board[1:4, 10:15] = 0
    heads = np.array([[8, 8], [2, 12]], np.int32)
    return board, heads, np.array([NORTH, NORTH], np.int8), np.ones(2, np.bool_)


class MmFill(unittest.TestCase):

    def test_until_isolated_plays_like_paranoid_all(self):
        with mock.patch.object(paranoid_all, "MAX_DEPTH", 2), mock.patch.object(paranoid_all, "TIME_LIMIT", 60):
            for game in boards(60, seed=13):
                board, heads, heading, alive, _ = from_game(game)
                me = int(np.flatnonzero(alive)[0])
                if nb_isolated(board, heads, alive, me):
                    continue
                with self.subTest():
                    self.assertEqual(fill.policy(board, heads, heading, alive, me, 0.0),
                                     paranoid_all.policy(board, heads, heading, alive, me, 0.0))

    def test_sealed_off_it_fills_the_room_it_can_use(self):
        board, heads, heading, alive = comb()
        fill.policy(board, heads, heading, alive, 0, 0.0)              # compiled before timing
        start = time.perf_counter()
        self.assertEqual(fill.policy(board, heads, heading, alive, 0, 0.0), RIGHT)
        self.assertLess(time.perf_counter() - start, 0.05)
        with mock.patch.object(paranoid_all, "MAX_DEPTH", 3):          # territory counts the teeth
            self.assertEqual(paranoid_all.policy(board, heads, heading, alive, 0, 0.0), LEFT)


if __name__ == "__main__":
    unittest.main()
