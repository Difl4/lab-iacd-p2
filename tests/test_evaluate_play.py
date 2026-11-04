"""The evaluation harness reproduces the reference games, and play.py honours the protocol."""

import time
import unittest

import numpy as np

import play
from tron.engine import TronGame, play_game
from tron.evaluate import evaluate, play_one


class EvaluationIsTheReferenceGame(unittest.TestCase):

    def test_play_one_reproduces_play_game_seed_for_seed(self):
        from agents.forward.play import play as forward
        from agents.greedy_space.play import play as greedy_space
        for seed in range(5):
            ours = play_one([greedy_space, forward, greedy_space], 24, 400, seed, 1.0)
            theirs = play_game([greedy_space, forward, greedy_space], size=24, max_turns=400, seed=seed)
            expected = [k for _, k in sorted((r.index, k) for r, k in theirs.ranking())]
            self.assertEqual([s["rank"] for s in ours], expected)

    def test_the_interval_separates_a_real_difference(self):
        report = evaluate({"greedy": "agents.greedy_space.play:play", "forward": "agents.forward.play:play"},
                          lineup=["greedy", "forward"], games=30, size=16, seed=0, workers=2)
        lo_g, hi_g = report.agents["greedy"].rank_interval()
        lo_f, hi_f = report.agents["forward"].rank_interval()
        self.assertLess(hi_g, lo_f)
        self.assertIn("greedy", str(report))


class PlayProtocol(unittest.TestCase):

    def test_play_answers_a_legal_move_on_the_tournament_board(self):
        game = TronGame(n_riders=14, size=128, seed=0)
        for index in range(14):
            board, position, opponents = game.observation(index)
            self.assertIn(play.play(board, position, opponents), ("forward", "left", "right"))

    def test_a_move_takes_well_under_the_second(self):
        game = TronGame(n_riders=14, size=128, seed=1)
        board, position, opponents = game.observation(0)
        play.play(board, position, opponents)
        start = time.perf_counter()
        for _ in range(20):
            play.play(board.copy(), position, opponents)
        self.assertLess((time.perf_counter() - start) / 20, 0.25)


if __name__ == "__main__":
    unittest.main()
