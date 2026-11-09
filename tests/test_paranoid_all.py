"""agents/mm_paranoid_all: with nobody outside the team it is agents/mm_paranoid; a rider outside it takes cells."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_paranoid import search as paranoid
from agents.mm_paranoid_all import search as paranoid_all
from tests.test_agent_contract import boards
from tron.encoding import NORTH, WEST, from_game


class ParanoidAll(unittest.TestCase):

    def test_without_riders_outside_the_team_plays_like_paranoid(self):
        with mock.patch.object(paranoid, "MAX_DEPTH", 2), mock.patch.object(paranoid_all, "MAX_DEPTH", 2), \
                mock.patch.object(paranoid, "TIME_LIMIT", 60), mock.patch.object(paranoid_all, "TIME_LIMIT", 60):
            for game in boards(60, seed=12):
                board, heads, heading, alive, _ = from_game(game)
                if alive.sum() > 1 + paranoid.OPPONENTS:
                    continue
                me = int(np.flatnonzero(alive)[0])
                with self.subTest():
                    self.assertEqual(paranoid_all.policy(board, heads, heading, alive, me, 0.0),
                                     paranoid.policy(board, heads, heading, alive, me, 0.0))

    def test_a_rider_outside_the_team_takes_the_cells_it_reaches_first(self):
        """Us and one team member on an open 16x16 board; a rider outside the team, next to the room on our
        side, takes part of it: our territory, and the value, fall."""
        board = np.zeros((16, 16), np.uint8)
        heads = np.array([[8, 4], [8, 12], [2, 4]], np.int32)
        for r, c in heads:
            board[r, c] = 1
        state = (board, heads[:2], np.array([NORTH, WEST], np.int8), np.ones(2, np.bool_), heads[2:])
        alone = (*state[:4], heads[:0])
        paranoid_all.deadline = time.perf_counter() + 60
        self.assertLess(paranoid_all.evaluate(state, 1), paranoid_all.evaluate(alone, 1))
        paranoid.deadline = time.perf_counter() + 60
        self.assertEqual(paranoid_all.evaluate(alone, 1), paranoid.evaluate(state[:4], 1))


if __name__ == "__main__":
    unittest.main()
