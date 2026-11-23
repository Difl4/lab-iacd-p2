"""Rule tests for tron.engine. Run with `python -m unittest`."""

import time
import unittest

import numpy as np

from tron.engine import (OCCUPIED, Rider, TronGame, advance, play_game, relative_move,
                         start_positions, torus_distance, turn)


def make_game(riders, size=10, max_turns=2000):
    """Build a game with hand-placed riders: [(row, col, direction), ...]."""
    game = TronGame(n_riders=len(riders), size=size, max_turns=max_turns, seed=0)
    game.board[:] = 0
    game.owner[:] = -1
    game.riders = []
    for i, (row, col, direction) in enumerate(riders):
        game.riders.append(Rider(i, f"P{i + 1}", row, col, direction))
        game.board[row, col] = OCCUPIED
        game.owner[row, col] = i
    return game


class MoveTests(unittest.TestCase):
    def test_turns(self):
        self.assertEqual(turn("north", "left"), "west")
        self.assertEqual(turn("north", "right"), "east")
        self.assertEqual(turn("west", "right"), "north")
        self.assertEqual(turn("south", "forward"), "south")

    def test_relative_move_rejects_reverse(self):
        self.assertEqual(relative_move("north", "east"), "right")
        self.assertEqual(relative_move("north", "west"), "left")
        self.assertEqual(relative_move("north", "north"), "forward")
        self.assertIsNone(relative_move("north", "south"))

    def test_wrapping(self):
        self.assertEqual(advance(0, 5, "north", (128, 128)), (127, 5))
        self.assertEqual(advance(127, 5, "south", (128, 128)), (0, 5))
        self.assertEqual(advance(3, 0, "west", (128, 128)), (3, 127))
        self.assertEqual(advance(3, 127, "east", (128, 128)), (3, 0))


class StartTests(unittest.TestCase):
    def test_distinct_rows_and_columns(self):
        rng = np.random.default_rng(1)
        for n in (2, 4, 14, 17):
            starts = start_positions(n, 128, rng)
            self.assertEqual(len({r for r, _, _ in starts}), n)
            self.assertEqual(len({c for _, c, _ in starts}), n)

    def test_fourteen_riders_are_about_29_cells_apart(self):
        starts = start_positions(14, 128, np.random.default_rng(2))
        nearest = min(torus_distance(a, b, 128)
                      for i, a in enumerate(starts) for b in starts[i + 1:])
        self.assertAlmostEqual(nearest, 29, delta=4)

    def test_seed_is_reproducible(self):
        self.assertEqual(start_positions(5, 128, np.random.default_rng(7)),
                         start_positions(5, 128, np.random.default_rng(7)))

    def test_start_cells_are_occupied(self):
        game = TronGame(n_riders=3, seed=3)
        self.assertEqual(int(game.board.sum()), 3)
        self.assertEqual(game.board.shape, (128, 128))


class CollisionTests(unittest.TestCase):
    def test_trail_is_left_behind(self):
        game = make_game([(5, 5, "east"), (0, 0, "east")])
        game.step({0: "forward", 1: "forward"})
        self.assertEqual(game.board[5, 5], OCCUPIED)
        self.assertEqual(game.board[5, 6], OCCUPIED)
        self.assertEqual(game.riders[0].position, (5, 6, "east"))

    def test_entering_trail_kills(self):
        game = make_game([(5, 5, "east"), (0, 0, "east")])
        game.board[5, 6] = OCCUPIED
        dead = game.step({0: "forward", 1: "forward"})
        self.assertEqual([r.index for r in dead], [0])
        self.assertEqual(game.riders[0].death_turn, 1)
        self.assertTrue(game.over)

    def test_same_cell_kills_everyone_involved(self):
        game = make_game([(5, 4, "east"), (5, 6, "west"), (0, 0, "south")])
        dead = game.step({0: "forward", 1: "forward", 2: "forward"})
        self.assertEqual(sorted(r.index for r in dead), [0, 1])
        self.assertEqual(game.board[5, 5], OCCUPIED)
        self.assertTrue(game.riders[2].alive)

    def test_head_on_swap_kills_both(self):
        game = make_game([(5, 4, "east"), (5, 5, "west")])
        dead = game.step({0: "forward", 1: "forward"})
        self.assertEqual(len(dead), 2)

    def test_dead_trails_stay(self):
        game = make_game([(5, 5, "east"), (0, 0, "east"), (8, 8, "east")])
        game.board[5, 6] = OCCUPIED
        game.step({})
        game.step({})
        self.assertEqual(game.board[5, 5], OCCUPIED)
        self.assertEqual(game.riders[0].position[:2], (5, 6))

    def test_illegal_move_becomes_forward(self):
        game = make_game([(5, 5, "east"), (0, 0, "east")])
        game.step({0: "backward", 1: "forward"})
        self.assertEqual(game.riders[0].position, (5, 6, "east"))
        self.assertEqual(game.riders[0].incidents, 1)


class OutcomeTests(unittest.TestCase):
    def test_turn_limit_ends_in_draw(self):
        game = make_game([(1, 1, "east"), (6, 1, "east")], size=10, max_turns=3)
        for _ in range(3):
            game.step({})
        self.assertTrue(game.over)
        self.assertEqual([rank for _, rank in game.ranking()], [1.5, 1.5])

    def test_ranking_by_survival(self):
        game = make_game([(1, 1, "east"), (3, 1, "east"), (5, 1, "east"), (7, 1, "east")])
        game.board[1, 2] = OCCUPIED  # P1 dies on turn 1
        game.board[3, 3] = OCCUPIED  # P2 dies on turn 2
        game.board[5, 3] = OCCUPIED  # P3 dies on turn 2
        game.step({})
        game.step({})
        self.assertTrue(game.over)
        ranks = {r.name: rank for r, rank in game.ranking()}
        self.assertEqual(ranks, {"P4": 1, "P2": 2.5, "P3": 2.5, "P1": 4})

    def test_observation_matches_protocol(self):
        game = TronGame(n_riders=3, seed=4)
        board, position, opponents = game.observation(0)
        self.assertEqual(board.shape, (128, 128))
        self.assertEqual(position, game.riders[0].position)
        self.assertEqual(len(opponents), 2)
        board[:] = 1  # the board is a private copy
        self.assertEqual(int(game.board.sum()), 3)


class AgentTests(unittest.TestCase):
    def test_failing_agents_play_forward(self):
        def crash(board, position, opponent_heads):
            raise ValueError

        def illegal(board, position, opponent_heads):
            return "backward"

        game = play_game([crash, illegal], size=16, max_turns=50, seed=5)
        self.assertTrue(game.over)
        self.assertTrue(all(r.incidents == game.turn or not r.alive for r in game.riders))

    def test_ask_agent_reports_the_time_and_applies_the_rules(self):
        from tron.engine import ask_agent

        def legal(board, position, opponent_heads):
            return "left"

        def slow(board, position, opponent_heads):
            time.sleep(0.03)
            return "left"

        game = TronGame(n_riders=2, size=16, seed=1)
        move, elapsed = ask_agent(legal, game, 0, timeout=1.0)
        self.assertEqual((move, game.riders[0].incidents), ("left", 0))
        self.assertLess(elapsed, 0.03)
        move, elapsed = ask_agent(slow, game, 1, timeout=0.01)
        self.assertEqual((move, game.riders[1].incidents), ("forward", 1))   # late: forward + incident
        self.assertGreaterEqual(elapsed, 0.03)

    def test_full_game_on_default_board(self):
        def straight(board, position, opponent_heads):
            return "forward"

        game = play_game([straight] * 4, seed=6)
        self.assertTrue(game.over)
        self.assertLessEqual(game.turn, 2000)


class TestMoveLimit(unittest.TestCase):
    def test_the_move_limit_is_the_staffs_1_5_s(self):
        """1 s in spec section 4; 1.5 s from the 24 Nov results (staff announcement, 23 Nov 2026)."""
        from tron.engine import think

        def slow(seconds):
            def play(board, position, opponent_heads):
                time.sleep(seconds)
                return "forward"
            return play
        observation = (None, (0, 0), [])
        self.assertEqual(think(slow(1.2), observation)[0], "forward")    # inside the limit now
        self.assertIsNone(think(slow(1.6), observation)[0])              # an incident, as before


if __name__ == "__main__":
    unittest.main()
