"""agents/mm_offensive: mm_maxn with the directed offensive strategy (our levels minimize the target's value)."""

import time
import unittest
from unittest import mock

import numpy as np

from agents.mm_maxn import search as maxn
from agents.mm_offensive import search as offensive
from agents.mm_paranoid_all.search import WIN
from tron.encoding import EAST, NORTH, WEST


def state(heads, heading, n=32):
    board = np.zeros((n, n), np.uint8)
    heads = np.array(heads, np.int32)
    for r, c in heads:
        board[r, c] = 1
    k = len(heads)
    return board, heads, np.array(heading, np.int8), np.ones(k, np.bool_), np.zeros(k, np.int64), k


class Offensive(unittest.TestCase):

    def setUp(self):
        maxn.stop = time.perf_counter() + 60

    def test_the_target_is_the_member_with_most_territory(self):
        s = state([[16, 16], [16, 4], [16, 28]], [NORTH, NORTH, NORTH])
        s[0][:, 22] = s[0][:, 31] = 1                        # two walls (a torus) box rider 2 into columns 23 .. 30
        self.assertEqual(offensive.leader(s), 1)

    def test_picks_the_move_worst_for_the_target_even_if_worse_for_us(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        by_move = {0: np.array([9, 5]), 1: np.array([2, 3]), 2: np.array([7, 4])}   # our move -> values
        with mock.patch.object(offensive, "turn", lambda st, d, moves, k, t: by_move[int(moves[0])]):
            move, value = offensive.search(s, 1, 1)
        self.assertEqual(move, 1)                            # 3 for the target, though only 2 for us

    def test_ties_go_to_the_move_best_for_us(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        by_move = {0: np.array([1, 3]), 1: np.array([6, 3]), 2: np.array([4, 5])}
        with mock.patch.object(offensive, "turn", lambda st, d, moves, k, t: by_move[int(moves[0])]):
            move, _ = offensive.search(s, 1, 1)
        self.assertEqual(move, 1)

    def test_our_death_is_worse_than_any_attack(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        by_move = {0: np.array([-WIN - 2, -WIN - 2]), 1: np.array([50, 900]), 2: np.array([-WIN - 1, 0])}
        with mock.patch.object(offensive, "turn", lambda st, d, moves, k, t: by_move[int(moves[0])]):
            move, _ = offensive.search(s, 3, 1)
        self.assertEqual(move, 1)                            # alive, though the target keeps 900

    def test_between_deaths_the_later(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        by_move = {0: np.array([-WIN - 3, 0]), 1: np.array([-WIN - 1, 400]), 2: np.array([-WIN - 2, 100])}
        with mock.patch.object(offensive, "turn", lambda st, d, moves, k, t: by_move[int(moves[0])]):
            move, _ = offensive.search(s, 3, 1)
        self.assertEqual(move, 1)                            # dies with 1 round left, the others sooner

    def test_everyone_dying_together_is_our_death(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        dead = (s[0], s[1], s[2], np.zeros(2, np.bool_), s[4], s[5])
        v = offensive.evaluate(dead, 2)
        self.assertEqual(v[0], -WIN - 2)
        self.assertEqual(v[1], 0)                            # the team's value as in mm_maxn

    def test_never_into_a_trail_while_a_cell_is_free(self):
        s = state([[10, 10], [20, 20]], [NORTH, NORTH])
        s[0][9, 10] = s[0][10, 9] = 1                        # forward and left are trails, right is free
        by_move = {0: np.array([5, 0]), 1: np.array([5, 0]), 2: np.array([-WIN - 1, -WIN - 1])}
        with mock.patch.object(offensive, "turn", lambda st, d, moves, k, t: by_move[int(moves[0])]):
            move, _ = offensive.search(s, 1, 1)
        self.assertEqual(move, 2)

    def test_policy_plays_a_legal_move(self):
        board, heads, heading, alive, *_ = state([[10, 10], [10, 14], [20, 20], [2, 2]], [EAST, WEST, NORTH, EAST])
        self.assertIn(offensive.policy(board, heads, heading, alive, 0, 0.0), (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
