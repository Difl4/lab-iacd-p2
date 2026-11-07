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


class SplitAcrossMachines(unittest.TestCase):
    """Two machines play disjoint seeds; their saved games pool into the report one run would give."""

    AGENTS = {"greedy": "agents.greedy_space.play:play", "forward": "agents.forward.play:play"}
    LINEUP = ["greedy", "forward", "greedy"]

    def test_two_halves_pool_into_the_whole(self):
        import tempfile
        from pathlib import Path
        from tron.evaluate import load_report, merge
        whole = evaluate(self.AGENTS, self.LINEUP, games=6, size=16, seed=10, workers=1)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.json", Path(d) / "b.json"
            evaluate(self.AGENTS, self.LINEUP, games=3, size=16, seed=10, workers=1).save(a)
            evaluate(self.AGENTS, self.LINEUP, games=3, size=16, seed=13, workers=1).save(b)
            pooled = merge([load_report(a), load_report(b)])
        self.assertEqual(pooled.games, 6)
        for name in ("greedy", "forward"):
            self.assertEqual(pooled.agents[name].ranks, whole.agents[name].ranks)

    def test_merge_refuses_what_cannot_be_pooled(self):
        from tron.evaluate import merge
        a = evaluate(self.AGENTS, self.LINEUP, games=2, size=16, seed=0, workers=1)
        with self.assertRaises(ValueError):
            merge([a, evaluate(self.AGENTS, self.LINEUP, games=2, size=16, seed=1, workers=1)])   # seed 1 twice
        with self.assertRaises(ValueError):
            merge([a, evaluate(self.AGENTS, ["forward", "greedy"], games=2, size=16, seed=5, workers=1)])
        with self.assertRaises(ValueError):
            merge([a, evaluate(self.AGENTS, self.LINEUP, games=2, size=20, seed=5, workers=1)])


class PooledRunsShareTheCode(unittest.TestCase):

    def test_merge_refuses_runs_of_different_code(self):
        from tron.evaluate import merge
        agents, lineup = SplitAcrossMachines.AGENTS, SplitAcrossMachines.LINEUP
        a = evaluate(agents, lineup, games=2, size=16, seed=0, workers=1)
        b = evaluate(agents, lineup, games=2, size=16, seed=2, workers=1)
        self.assertTrue(a.code and a.code == b.code)
        b.code = "another version"
        with self.assertRaises(ValueError):
            merge([a, b])

    def test_the_fingerprint_follows_the_sources(self):
        import tempfile
        from pathlib import Path
        from tron.evaluate import code_fingerprint
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tron").mkdir()
            f = Path(d) / "tron" / "x.py"
            f.write_text("a = 1\n")
            before = code_fingerprint(Path(d))
            f.write_text("a = 2\n")
            self.assertNotEqual(before, code_fingerprint(Path(d)))


class IncidentsAreLoud(unittest.TestCase):

    def test_a_report_with_incidents_says_so_under_the_table(self):
        def slow(board, position, opponents):
            time.sleep(0.02)
            return "forward"
        report = evaluate({"slow": slow, "greedy": "agents.greedy_space.play:play"}, ["slow", "greedy"],
                          games=1, size=12, seed=0, workers=1, timeout=0.01)
        self.assertIn("WARNING", str(report))
        clean = evaluate({"greedy": "agents.greedy_space.play:play"}, ["greedy", "greedy"],
                         games=1, size=12, seed=0, workers=1)
        self.assertNotIn("WARNING", str(clean))
