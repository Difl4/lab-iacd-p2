"""agents/mm_iterative: one round deep it is agents/mm_alphabeta, and it always answers before the deadline."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_alphabeta import search as alphabeta
from agents.mm_iterative import search as iterative
from tests.test_agent_contract import boards
from tron.encoding import from_game
from tron.engine import TronGame


class IterativeDeepening(unittest.TestCase):

    def test_one_round_deep_it_plays_like_alphabeta(self):
        with mock.patch.object(iterative, "MAX_DEPTH", 1), mock.patch.object(iterative, "TIME_LIMIT", 60):
            for game in boards(60, seed=11):
                board, heads, heading, alive, _ = from_game(game)
                me = int(np.flatnonzero(alive)[0])
                with self.subTest():   # neither policy writes to its arguments
                    self.assertEqual(iterative.policy(board, heads, heading, alive, me, 0.0),
                                     alphabeta.policy(board, heads, heading, alive, me, 0.0))

    def test_answers_soon_after_the_deadline_on_the_tournament_board(self):
        board, heads, heading, alive, _ = from_game(TronGame(4, 128, seed=0))
        start = time.perf_counter()
        iterative.policy(board, heads, heading, alive, 0, 0.0)
        self.assertLess(time.perf_counter() - start, iterative.TIME_LIMIT + 0.1)


if __name__ == "__main__":
    unittest.main()
