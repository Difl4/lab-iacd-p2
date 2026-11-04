"""The batched layer and VecTron: equal to the reference games, reproducible, and well-formed."""

import unittest

import numpy as np

from tron.encoding import from_game
from tron.engine import MOVES, TronGame

try:
    from tron.env import VecTron
    from tron.optimized import batch as B
    from tron.standard import features as s_feat
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


@unittest.skipUnless(HAVE_NUMBA, "the batched layer needs Numba")
class BatchStepMatchesTheEngine(unittest.TestCase):

    def test_a_batch_of_games_steps_like_the_reference(self):
        games, riders, size = 40, 5, 10
        refs = [TronGame(riders, size, max_turns=150, seed=s) for s in range(games)]
        arrays = [from_game(g) for g in refs]
        board, heads, heading, alive, death = (np.stack([a[i] for a in arrays]) for i in range(5))
        turn, done = np.zeros(games, np.int32), np.zeros(games, np.bool_)
        rng = np.random.default_rng(0)
        while not done.all():
            moves = rng.integers(0, 3, (games, riders)).astype(np.int8)
            for g, game in enumerate(refs):
                if not game.over:
                    game.step({i: MOVES[m] for i, m in enumerate(moves[g])})
            B.nb_batch_step(board, heads, heading, alive, death, turn, done, 150, moves)
            for g, game in enumerate(refs):
                np.testing.assert_array_equal(board[g], game.board)
                np.testing.assert_array_equal(alive[g], [r.alive for r in game.riders])
                self.assertEqual(bool(done[g]), game.over)
        ranks = np.zeros((games, riders))
        B.nb_batch_ranks(alive, death, np.full(games, riders, np.int32), ranks)
        for g, game in enumerate(refs):
            np.testing.assert_array_equal(ranks[g], [k for _, k in sorted((r.index, k) for r, k in game.ranking())])

    def test_windows_match_the_standard_window_and_mark_opponents(self):
        env = VecTron(8, 4, size=16, seed=1, obs=("window",), window=9)
        obs = env.reset()
        for _ in range(5):
            obs, _, _ = env.step(np.zeros((8, 4), np.int8))
        for g in range(8):
            for i in range(4):
                if not obs["alive"][g, i]:
                    continue
                expected = s_feat.window(env.board[g], *env.heads[g, i], env.heading[g, i], 9)
                np.testing.assert_array_equal(obs["window"][g, i, B.TRAILS], expected)
                self.assertTrue((obs["window"][g, i, B.OPPONENT_HEADS] <= expected).all())


@unittest.skipUnless(HAVE_NUMBA, "VecTron needs Numba")
class VecTronContract(unittest.TestCase):

    def test_a_game_seed_opens_like_the_reference_engine(self):
        env = VecTron(6, 4, size=32, seed=3)
        env.reset()
        for g in range(6):
            ref = TronGame(4, 32, seed=int(env.game_seed[g]))
            board, heads, heading, alive, _ = from_game(ref)
            np.testing.assert_array_equal(env.board[g], board)
            np.testing.assert_array_equal(env.heads[g], heads)
            np.testing.assert_array_equal(env.heading[g], heading)

    def test_rank_rewards_sum_to_the_rank_formula_and_games_restart(self):
        env = VecTron(32, 4, size=16, seed=0, learner=1)
        env.reset()
        finished = 0
        for _ in range(200):
            _, reward, info = env.step(np.zeros((32, 4), np.int8))
            for g in np.flatnonzero(info["done"]):
                finished += 1
                self.assertAlmostEqual(float(reward[g].sum()), 2.0, places=5)   # sum of (4 - rank) / 3
                self.assertTrue(((reward[g] >= 0) & (reward[g] <= 1)).all())
            self.assertTrue((reward[~info["done"]] == 0).all())
        self.assertGreater(finished, 32)
        self.assertFalse(env.done.any())

    def test_padding_slots_never_play_and_are_never_ranked(self):
        env = VecTron(16, (2, 6), size=16, seed=2)
        obs = env.reset()
        self.assertGreater(len(set(env.count.tolist())), 1)
        ended = 0
        for _ in range(80):
            counts = env.count.copy()                     # the counts of the games this step plays
            obs, reward, info = env.step(np.zeros((16, 6), np.int8))
            padding = np.arange(6)[None, :] >= counts[:, None]
            self.assertTrue((info["ranks"][padding] == 0).all())
            self.assertTrue((reward[padding] == 0).all())
            ended += int(info["done"].sum())
            self.assertFalse(obs["alive"][np.arange(6)[None, :] >= env.count[:, None]].any())
        self.assertGreater(ended, 0)

    def test_a_seed_reproduces_the_whole_run(self):
        def run():
            env = VecTron(8, 4, size=16, seed=11, learner=2, obs=("window", "moves"))
            obs = env.reset()
            rng = np.random.default_rng(5)
            out = []
            for _ in range(60):
                obs, reward, info = env.step(rng.integers(0, 3, (8, 4)))
                out.append((obs["window"].copy(), obs["moves"].copy(), reward.copy()))
            return out
        for (w1, m1, r1), (w2, m2, r2) in zip(run(), run()):
            np.testing.assert_array_equal(w1, w2)
            np.testing.assert_array_equal(m1, m2)
            np.testing.assert_array_equal(r1, r2)

    def test_learner_marks_only_the_learners_living_slots(self):
        env = VecTron(4, 5, size=16, seed=0, learner=2)
        obs = env.reset()
        self.assertTrue(obs["learner"][:, :2].all())
        self.assertFalse(obs["learner"][:, 2:].any())


if __name__ == "__main__":
    unittest.main()
