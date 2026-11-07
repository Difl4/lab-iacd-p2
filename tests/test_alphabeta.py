"""agents/mm_alphabeta against agents/minimax: pruning must never change the move, only skip work."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_alphabeta import search as alphabeta
from agents.minimax import search as minimax
from tests.test_agent_contract import boards
from tron.encoding import from_game


def counted(module, board, heads, heading, alive, me):
    """(move, positions evaluated) of the module's policy."""
    calls = []
    evaluate = module.evaluate

    def counting(state):
        calls.append(1)
        return evaluate(state)

    with mock.patch.object(module, "evaluate", counting):
        move = module.policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), me, 0.0)
    return move, len(calls)


class AlphaBetaIsMinimaxWithLessWork(unittest.TestCase):

    def test_same_move_and_no_more_positions(self):
        for depth in (1, 2):
            pruned, total = 0, 0
            with mock.patch.object(minimax, "DEPTH", depth), mock.patch.object(alphabeta, "DEPTH", depth):
                for game in boards(60, seed=11):
                    board, heads, heading, alive, _ = from_game(game)
                    me = int(np.flatnonzero(alive)[0])
                    a, a_calls = counted(minimax, board, heads, heading, alive, me)
                    b, b_calls = counted(alphabeta, board, heads, heading, alive, me)
                    with self.subTest(depth=depth):
                        self.assertEqual(a, b)
                        self.assertLessEqual(b_calls, a_calls)
                    pruned, total = pruned + a_calls - b_calls, total + a_calls
            self.assertGreater(pruned, 0, f"depth {depth}: nothing was pruned")


if __name__ == "__main__":
    unittest.main()
