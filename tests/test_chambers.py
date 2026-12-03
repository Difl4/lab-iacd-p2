"""The chamber tree's values: exact on boards drawn by hand, against the room tree of `fill`, and both twins alike."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs_chambers import search as agent
from tests.test_mm_brs_fast import positions, state_of
from tests.test_twins import random_board, random_riders
from tron.optimized.chambers import nb_chamber_values
from tron.standard.chambers import chamber_values
from tron.standard.features import territory
from tron.standard.fill import _biconnected, _colour_ub, _room_tree

IMPLS = {"standard": chamber_values, "optimized": nb_chamber_values}


def drawn(*rows):
    """A square board (walls all around) from its rows: `.` free, digits the heads, anything else a wall."""
    n = max(len(rows), *map(len, rows)) + 2
    board = np.ones((n, n), np.uint8)
    heads = {}
    for r, row in enumerate(rows, 1):
        for c, x in enumerate(row, 1):
            if x == ".":
                board[r, c] = 0
            elif x.isdigit():
                heads[int(x)] = (r, c)
    return board, np.array([heads[i] for i in sorted(heads)], np.int32), np.ones(len(heads), np.bool_)


class HandDrawn(unittest.TestCase):

    def check(self, expected, *rows):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                np.testing.assert_array_equal(f(*drawn(*rows)), expected)

    def test_a_chamber_on_the_battlefront_keeps_its_size(self):
        # the door ties; each side is a 3x3 room less the head, 5 cells of one colour and 3 of the other: 2 * 3 + 1
        self.check([7, 7],
                   "...#...",
                   "0.....1",
                   "...#...")

    def test_away_from_the_battlefront_a_chamber_and_its_child_add_up(self):
        # rider 0: 2x3 room, door, 2x2 room; rider 1 elsewhere. 5 cells + 1 + 4
        self.check([10, 0],
                   "0..#..#1",
                   "......##")

    def test_only_the_steps_count_on_the_way_to_the_battlefront(self):
        # rider 0's 4x4 room (15 cells) has one door (row 4) to a corridor whose second cell ties; rider 1
        # has the 7 after it. Going: 6 steps to the corner + 1 corridor cell. Staying: 15. Never 15 + 1.
        self.check([15, 7],
                   "0...#####",
                   "....#####",
                   "....#####",
                   ".............1")

    def test_the_battlefront_wins_when_it_is_larger(self):
        # the head stands in its own room, one step from the door of a larger one shared with rider 1
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.ones((20, 20), np.uint8)
                board[4:9, 2:5] = 0                          # rider 0's own room, 15 cells with the head's
                board[6, 5] = 0                              # its door
                board[2:12, 6:18] = 0                        # the shared room
                heads = np.array([[6, 4], [6, 17]], np.int32)
                board[6, 4] = board[6, 17] = 1
                value = f(board, heads, np.ones(2, np.bool_))[0]
                shared = territory(board, heads, np.ones(2, np.bool_))[0] - 15      # its cells past the door
                self.assertGreater(shared, 30)
                self.assertEqual(value, 1 + shared)          # the door's step + the room, not + the 13 behind

    def test_a_pocket_behind_us_is_worth_less_than_the_open_room(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.ones((50, 50), np.uint8)
                board[1:41, 12:49] = 0
                board[18:23, 4:9] = 0
                board[20, 9:12] = 0
                board[20, 10] = board[20, 40] = 1
                self.assertGreater(f(board, np.array([[20, 10], [20, 40]], np.int32), np.ones(2, np.bool_))[0], 400)

    def test_the_head_is_part_of_the_graph(self):
        # a ring through the head: one chamber, not two dead ends entered through the head's first neighbour
        self.check([7, 0],
                   "...##",
                   "0#.#1",
                   "...##")

    def test_around_the_torus(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.ones((6, 6), np.uint8)
                board[2, 1:] = 0
                np.testing.assert_array_equal(f(board, np.array([[2, 0]], np.int32), np.ones(1, np.bool_)), [5])

    def test_the_dead_and_two_heads_on_one_cell_are_worth_nothing(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.zeros((8, 8), np.uint8)
                heads = np.array([[1, 1], [5, 5], [5, 5]], np.int32)
                board[1, 1] = board[5, 5] = 1
                values = f(board, heads, np.array([False, True, True]))
                np.testing.assert_array_equal(values, [0, 0, 0])


class Random(unittest.TestCase):

    def test_twins_agree_and_never_exceed_the_territory(self):
        rng = np.random.default_rng(1)
        for trial in range(400):
            n = int(rng.choice([4, 6, 8, 11, 16]))
            board = random_board(rng, n, rng.choice([0.0, 0.2, 0.35, 0.45]))
            heads, _, alive = random_riders(rng, board, int(rng.integers(1, 6)))
            expected = chamber_values(board, heads, alive)
            np.testing.assert_array_equal(nb_chamber_values(board, heads, alive), expected, err_msg=f"trial {trial}")
            self.assertTrue((expected <= territory(board, heads, alive)).all())

    def test_twins_agree_on_the_tournament_board(self):
        for board, heads, _, alive in positions(8, 128, 3, seed=500, max_turns=200):
            np.testing.assert_array_equal(nb_chamber_values(board, heads, alive), chamber_values(board, heads, alive))

    def test_alone_it_is_the_room_tree_of_the_endgame(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            n = 12
            board = random_board(rng, n, 0.35)
            r, c = (int(x) for x in rng.integers(0, n, 2))
            board[r, c] = 1

            def neighbours(v):
                out = [((v // n + dr) % n, (v % n + dc) % n) for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1))]
                return [a * n + b for a, b in out if board[a, b] == 0 or (a, b) == (r, c)]

            blocks, cut = _biconnected(r * n + c, neighbours, n * n)
            tree = _room_tree(blocks, cut, r * n + c, [(v // n + v % n) % 2 == 0 for v in range(n * n)])
            for f in IMPLS.values():
                self.assertEqual(f(board, np.array([[r, c]], np.int32), np.ones(1, np.bool_))[0], tree)


class Agent(unittest.TestCase):

    def test_a_leaf_is_our_value_minus_the_opponents(self):
        for case in positions(4, 16, 3, seed=600):
            board, heads, heading, alive, _ = state_of(*case)
            got = agent._evaluate(board, heads, alive, len(alive), 0, np.zeros(2, np.int64), np.inf)
            values = chamber_values(board, heads, alive)
            self.assertEqual(got, values[0] - values[1:].sum())

    def test_the_search_leaves_the_board_untouched(self):
        for case in positions(3, 12, 3, seed=700):
            state, before = state_of(*case), case[0].copy()
            agent.clear()
            with mock.patch.object(agent.base, "deadline", np.inf):
                agent.search(state, 2)
            np.testing.assert_array_equal(case[0], before)


if __name__ == "__main__":
    unittest.main()
