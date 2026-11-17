"""agents/mm_table (mm_ordering with the other riders moving by the P(straight) table) and agents/mm_brs_table."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_table import search as brs_table
from agents.mm_ordering import search as ordering
from agents.mm_paranoid_all import search as paranoid_all
from agents.mm_table import clock, opponents
from agents.mm_table import search as table
from tests.test_agent_contract import boards
from tron.encoding import EAST, NORTH, from_game
from tron.optimized.fill import nb_isolated

T = opponents.TABLE


def open_board(n=32):
    return np.zeros((n, n), np.uint8)


class Opponents(unittest.TestCase):

    def test_probabilities_follow_the_table(self):
        board = open_board()
        heads, heading = np.array([[16, 16]], np.int32), np.array([NORTH], np.int8)
        board[16, 16] = 1
        for prev in (0, 1):
            probs = opponents.move_probs(board, heads, heading, np.array([prev]), 0, T)
            self.assertAlmostEqual(probs[0], T[prev, 1, 4])                 # 3 free moves, open road
            self.assertAlmostEqual(probs[1], probs[2])
            self.assertAlmostEqual(probs.sum(), 1.0)

    def test_a_move_into_a_trail_gets_nothing(self):
        board = open_board()
        board[15, 16] = 1                                                    # the cell ahead
        probs = opponents.move_probs(board, np.array([[16, 16]], np.int32), np.array([NORTH], np.int8),
                                     np.array([0]), 0, T)
        self.assertEqual(probs[0], 0.0)
        self.assertAlmostEqual(probs[1], 0.5)

    def test_most_likely_move(self):
        board = open_board()
        heads, heading = np.array([[16, 16]], np.int32), np.array([NORTH], np.int8)
        self.assertEqual(opponents.predicted_move(board, heads, heading, np.array([0]), 0, T), 0)  # keeps straight
        board[14, :] = 1                                                    # a wall 1 cell ahead, after a turn
        board[10:20, 10] = 1                                                # the left side is short
        self.assertEqual(opponents.predicted_move(board, heads, heading, np.array([1]), 0, T), 2)  # turns right

    def test_previous_move_read_between_calls(self):
        board = open_board()
        heads = np.array([[16, 16], [5, 5]], np.int32)
        opponents._last.clear()
        opponents.root_prev(board, heads, np.array([NORTH, NORTH], np.int8), 0)
        prev = opponents.root_prev(board, np.array([[15, 16], [5, 6]], np.int32),
                                   np.array([NORTH, EAST], np.int8), 0)
        self.assertEqual(list(prev), [0, 1])                                # we went straight, it turned


class Clock(unittest.TestCase):

    def test_lateness_shrinks_the_next_budget(self):
        with mock.patch.object(clock, "_worst", [0.0]):
            first = clock.deadline() - time.perf_counter()
            clock.finished(time.perf_counter() - 0.02)                     # 20 ms late
            self.assertAlmostEqual(first - (clock.deadline() - time.perf_counter()), 0.04, places=2)
            self.assertLess(first, clock.LIMIT_S - clock.RESERVE_S + 1e-3)


class MmTable(unittest.TestCase):

    def test_without_riders_outside_the_team_plays_like_mm_ordering(self):
        with mock.patch.object(table, "MAX_DEPTH", 2), mock.patch.object(paranoid_all, "MAX_DEPTH", 2), \
                mock.patch.object(clock, "LIMIT_S", 60), mock.patch.object(paranoid_all, "TIME_LIMIT", 60):
            for game in boards(60, seed=17):
                board, heads, heading, alive, _ = from_game(game)
                me = int(np.flatnonzero(alive)[0])
                if alive.sum() > 3 or nb_isolated(board, heads, alive, me):
                    continue
                with self.subTest():
                    self.assertEqual(table.policy(board, heads, heading, alive, me, 0.0),
                                     ordering.policy(board, heads, heading, alive, me, 0.0))


class MmBrsTable(unittest.TestCase):

    def test_cutting_unlikely_replies_searches_less(self):
        board = open_board(64)
        heads = np.array([[32, 32], [20, 40], [44, 20], [10, 10]], np.int32)
        heading = np.array([NORTH, NORTH, EAST, NORTH], np.int8)
        for r, c in heads:
            board[r, c] = 1
        counted = []

        def evaluations(cut):
            calls = [0]
            real = table.evaluate

            def count(state, depth):
                calls[0] += 1
                return real(state, depth)
            with mock.patch.object(brs_table, "CUT", cut), mock.patch.object(table, "evaluate", count), \
                    mock.patch.object(brs_table, "MAX_DEPTH", 2), mock.patch.object(clock, "LIMIT_S", 60):
                brs_table.policy(board, heads, heading, np.ones(4, np.bool_), 0, 0.0)
            counted.append(calls[0])
        evaluations(0.0)
        evaluations(0.05)
        self.assertLess(counted[1], counted[0] / 2)


if __name__ == "__main__":
    unittest.main()
