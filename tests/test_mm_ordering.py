"""agents/mm_ordering: trying the previous depth's best move first never changes the value, only the work."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_ordering import search as ordering
from agents.mm_paranoid.search import nearest_opponents
from agents.mm_paranoid_all import search as base
from tests.test_agent_contract import boards
from tests.test_mm_fill import comb
from tron.encoding import RIGHT, from_game


def root_state(board, heads, heading, alive, me):
    team = nearest_opponents(heads, alive, me, board.shape[0], base.OPPONENTS)
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    return (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), heads[others])


class MmOrdering(unittest.TestCase):

    def test_same_value_at_every_depth_with_fewer_positions(self):
        """Iterative deepening to 3 rounds, both ways: every depth gives the same value, and the ordered search
        evaluates fewer positions in all."""
        calls = []
        evaluate = base.evaluate

        def counting(state, depth):
            calls.append(1)
            return evaluate(state, depth)

        plain, ordered = 0, 0
        with mock.patch.object(base, "evaluate", counting):
            for game in boards(40, seed=14):
                board, heads, heading, alive, _ = from_game(game)
                if alive.sum() < 2:
                    continue
                state = root_state(board, heads, heading, alive, int(np.flatnonzero(alive)[0]))
                base.deadline = time.perf_counter() + 600
                ordering.best_moves.clear()
                for depth in (1, 2, 3):
                    calls.clear()
                    _, value = base.search(state, depth)
                    plain += len(calls)
                    calls.clear()
                    _, ordered_value = ordering.search(state, depth)
                    ordered += len(calls)
                    with self.subTest(depth=depth):
                        self.assertEqual(ordered_value, value)
        self.assertLess(ordered, plain)

    def test_sealed_off_it_fills(self):
        board, heads, heading, alive = comb()
        self.assertEqual(ordering.policy(board, heads, heading, alive, 0, 0.0), RIGHT)


if __name__ == "__main__":
    unittest.main()
