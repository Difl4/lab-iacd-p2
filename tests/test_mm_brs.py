"""agents/mm_brs: tests for Best-Reply Search until sealed off, then the endgame fill."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_brs import search as brs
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


class MmBrs(unittest.TestCase):

    def test_brs_policy_execution(self):
        """Verifica se o mm_brs executa a procura sem erros e respeita o tempo limite."""
        with mock.patch.object(base := brs.base, "MAX_DEPTH", 2), mock.patch.object(base, "TIME_LIMIT", 0.75):
            for game in boards(20, seed=42):
                board, heads, heading, alive, _ = from_game(game)
                me = int(np.flatnonzero(alive)[0])
                if nb_isolated(board, heads, alive, me):
                    continue
                with self.subTest():
                    start = time.perf_counter()
                    move = brs.policy(board, heads, heading, alive, me, 0.0)
                    elapsed = time.perf_counter() - start
                    self.assertIn(move, (0, 1, 2))
                    self.assertLess(elapsed, 0.85)

    def test_sealed_off_it_fills_the_room_it_can_use(self):
        """Quando isolado, desativa a pesquisa BRS e executa o enchimento ideal (como no mm_fill)."""
        board, heads, heading, alive = comb()
        brs.policy(board, heads, heading, alive, 0, 0.0)              # compilação prévia antes de medir tempo
        start = time.perf_counter()
        
        # isolado: o solver de enchimento escolhe RIGHT em < 0.05 s
        self.assertEqual(brs.policy(board, heads, heading, alive, 0, 0.0), RIGHT)
        self.assertLess(time.perf_counter() - start, 0.05)
        
        # sem enchimento, a pesquisa comum escolheria LEFT por contar mal os dentes da grelha
        with mock.patch.object(paranoid_all, "MAX_DEPTH", 3):
            self.assertEqual(paranoid_all.policy(board, heads, heading, alive, 0, 0.0), LEFT)


if __name__ == "__main__":
    unittest.main()