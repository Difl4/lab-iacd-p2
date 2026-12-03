"""The core's standard and optimized twins agree, and both agree with the reference engine.

Every check runs against both implementations (`IMPLS`); a function added to one must be added to
the other with the same name (plus `nb_`) and pass the same tests. Agents have their own contract,
discovered folder by folder: tests/test_agent_contract.py.
"""

import unittest
from collections import deque

import numpy as np

from tron.encoding import DC, DR, from_game
from tron.engine import MOVES, TronGame
from tron.standard import features as s_feat
from tron.standard import rules as s_rules

try:
    from tron.optimized import features as o_feat
    from tron.optimized import rules as o_rules
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

IMPLS = {"standard": {"step": s_rules.step, "step_undoable": s_rules.step_undoable, "undo_step": s_rules.undo_step,
                      "ranks": s_rules.ranks, "space": s_feat.space,
                      "territory": s_feat.territory, "territory_front": s_feat.territory_front,
                      "window": s_feat.window,
                      "next_cells": s_feat.next_cells, "move_features": s_feat.move_features}}
if HAVE_NUMBA:
    IMPLS["optimized"] = {"step": o_rules.nb_step, "step_undoable": o_rules.nb_step_undoable,
                          "undo_step": o_rules.nb_undo_step, "ranks": o_rules.nb_ranks, "space": o_feat.nb_space,
                          "territory": o_feat.nb_territory,
                          "territory_front": o_feat.nb_territory_front, "window": o_feat.nb_window,
                          "next_cells": o_feat.nb_next_cells, "move_features": o_feat.nb_move_features}


def random_board(rng, n, density):
    return (rng.random((n, n)) < density).astype(np.uint8)


def random_riders(rng, board, count):
    n = board.shape[0]
    cells = rng.choice(n * n, size=count, replace=False)
    heads = np.stack([cells // n, cells % n], axis=1).astype(np.int32)
    for r, c in heads:
        board[r, c] = 1
    heading = rng.integers(0, 4, count).astype(np.int8)
    alive = rng.random(count) < 0.8
    alive[0] = True
    return heads, heading, alive


def brute_territory(board, heads, alive):
    """Independent oracle: one BFS per rider, then the strict minimum of the distances."""
    n = board.shape[0]
    dists = []
    for i in range(len(alive)):
        d = np.full(board.shape, np.iinfo(np.int32).max, np.int64)
        if alive[i]:
            d[tuple(heads[i])] = 0
            q = deque([tuple(heads[i])])
            while q:
                r, c = q.popleft()
                for k in range(4):
                    nr, nc = (r + DR[k]) % n, (c + DC[k]) % n
                    if board[nr, nc] == 0 and d[nr, nc] > d[r, c] + 1:
                        d[nr, nc] = d[r, c] + 1
                        q.append((nr, nc))
        dists.append(d)
    d = np.stack(dists)
    best = d.min(axis=0)
    unique = (d == best).sum(axis=0) == 1
    counts = np.zeros(len(alive), np.int32)
    for i in range(len(alive)):
        counts[i] = int(((d[i] == best) & unique & (board == 0) & (best < np.iinfo(np.int32).max)).sum())
    return counts


class RulesMatchTheEngine(unittest.TestCase):
    """Differential: random games on small boards, where collisions of every kind are frequent."""

    def check_games(self, step, games, riders, size):
        rng = np.random.default_rng(12345)
        for seed in range(games):
            game = TronGame(riders, size, max_turns=200, seed=seed)
            board, heads, heading, alive, death = from_game(game)
            turn = 0
            while not game.over:
                moves = rng.integers(0, 3, riders).astype(np.int8)
                game.step({i: MOVES[m] for i, m in enumerate(moves)})
                turn = step(board, heads, heading, alive, death, turn, moves)
                ref = from_game(game)
                for name, mine, theirs in zip(("board", "heads", "heading", "alive", "death"),
                                              (board, heads, heading, alive, death), ref):
                    if name in ("heads", "heading"):          # a dead rider's position is not ours to keep
                        mine, theirs = mine[alive], theirs[ref[3]]
                    np.testing.assert_array_equal(mine, theirs, err_msg=f"seed {seed} turn {turn}: {name}")
            self.assertEqual(turn, game.turn)
            expected = [rank for _, rank in sorted(((r.index, k) for r, k in game.ranking()))]
            np.testing.assert_array_equal(IMPLS["standard"]["ranks"](alive, death), expected)

    def test_every_impl_steps_like_the_engine(self):
        for impl, f in IMPLS.items():
            for riders, size in ((2, 6), (4, 8), (6, 12)):
                with self.subTest(impl=impl, riders=riders, size=size):
                    self.check_games(f["step"], games=150, riders=riders, size=size)

    def test_head_on_swap_kills_both(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.zeros((8, 8), np.uint8)
                heads = np.array([[3, 3], [3, 4]], np.int32)
                board[3, 3] = board[3, 4] = 1
                heading = np.array([1, 3], np.int8)          # facing each other
                alive, death = np.ones(2, np.bool_), np.full(2, -1, np.int32)
                f["step"](board, heads, heading, alive, death, 0, np.zeros(2, np.int8))
                self.assertFalse(alive.any())
                np.testing.assert_array_equal(death, [1, 1])

    def test_ranks_share_ties(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                alive = np.array([False, True, True, False])
                death = np.array([5, -1, -1, 2], np.int32)
                np.testing.assert_array_equal(f["ranks"](alive, death), [3, 1.5, 1.5, 4])


class StepCanBeUndone(unittest.TestCase):
    """step_undoable plays like step, and undo_step puts back every array exactly, also several turns deep."""

    def test_undoable_step_plays_like_step_and_undoes_exactly(self):
        for impl, f in IMPLS.items():
            for riders, size in ((2, 6), (4, 8), (6, 12)):
                with self.subTest(impl=impl, riders=riders, size=size):
                    rng = np.random.default_rng(777)
                    for seed in range(60):
                        board, heads, heading, alive, _ = from_game(TronGame(riders, size, seed=seed))
                        records, before = [], []
                        while alive.sum() > 1 and len(records) < 40:
                            moves = rng.integers(0, 3, riders).astype(np.int64)
                            state = (board.copy(), heads.copy(), heading.copy(), alive.copy())
                            expected = tuple(a.copy() for a in state)
                            IMPLS["standard"]["step"](*expected, np.full(riders, -1, np.int32), 0, moves)
                            undo = np.empty((riders, s_rules.UNDO_COLUMNS), np.int32)
                            f["step_undoable"](board, heads, heading, alive, moves, undo)
                            np.testing.assert_array_equal(board, expected[0])
                            np.testing.assert_array_equal(alive, expected[3])
                            np.testing.assert_array_equal(heads[alive], expected[1][alive])
                            np.testing.assert_array_equal(heading[alive], expected[2][alive])
                            records.append(undo)
                            before.append(state)
                        for undo, state in zip(reversed(records), reversed(before)):
                            f["undo_step"](board, heads, heading, alive, undo)
                            for mine, theirs in zip((board, heads, heading, alive), state):
                                np.testing.assert_array_equal(mine, theirs, err_msg=f"seed {seed}")

    def test_two_riders_into_one_free_cell_undo_to_free(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.zeros((8, 8), np.uint8)
                heads = np.array([[3, 2], [3, 4]], np.int32)
                board[3, 2] = board[3, 4] = 1
                heading = np.array([1, 3], np.int8)          # both enter (3, 3)
                alive = np.ones(2, np.bool_)
                undo = np.empty((2, s_rules.UNDO_COLUMNS), np.int32)
                f["step_undoable"](board, heads, heading, alive, np.zeros(2, np.int64), undo)
                self.assertFalse(alive.any())
                self.assertEqual(board[3, 3], 1)
                f["undo_step"](board, heads, heading, alive, undo)
                self.assertEqual(board[3, 3], 0)
                self.assertTrue(alive.all())
                np.testing.assert_array_equal(heads, [[3, 2], [3, 4]])


class FeaturesAgree(unittest.TestCase):

    def test_twins_agree_on_random_boards(self):
        rng = np.random.default_rng(7)
        for trial in range(300):
            n = int(rng.choice([5, 8, 13]))
            board = random_board(rng, n, rng.uniform(0, 0.5))
            heads, heading, alive = random_riders(rng, board, int(rng.integers(1, 5)))
            me = 0
            r, c = heads[me]
            k = int(rng.choice([1, 3, 7, 11]))
            results = {}
            for impl, f in IMPLS.items():
                results[impl] = (f["space"](board, r, c), f["territory"](board, heads, alive),
                                 f["window"](board, r, c, heading[me], k),
                                 f["next_cells"](board, heads, heading, alive, me),
                                 f["move_features"](board.copy(), heads.copy(), heading, alive, me))
            first = results["standard"]
            np.testing.assert_array_equal(first[1], brute_territory(board, heads, alive), err_msg=f"trial {trial}")
            for impl, res in results.items():
                for name, a, b in zip(("space", "territory", "window", "next_cells", "move_features"), first, res):
                    np.testing.assert_array_equal(a, b, err_msg=f"trial {trial}: {impl} {name}")

    def test_territory_front(self):
        rng = np.random.default_rng(12)
        for trial in range(150):
            n = int(rng.choice([5, 8, 13, 16]))
            board = random_board(rng, n, rng.choice([0.0, 0.2, 0.4]))
            heads, _, alive = random_riders(rng, board, int(rng.integers(1, 6)))
            expected = IMPLS["standard"]["territory_front"](board, heads, alive, 0)
            for impl, f in IMPLS.items():
                counts, front = f["territory_front"](board, heads, alive, 0)
                np.testing.assert_array_equal(counts, f["territory"](board, heads, alive))
                self.assertEqual(front, expected[1], f"trial {trial}: {impl}")
        board = np.ones((7, 7), np.uint8)
        board[1] = 0
        board[1, 0] = board[1, 4] = 1                 # rider 0 owns 1 and 6: 1 meets the tie (2), 6 meets rider 1's 5
        for impl, f in IMPLS.items():
            heads = np.array([[1, 0], [1, 4]], np.int32)
            self.assertEqual(f["territory_front"](board, heads, np.ones(2, np.bool_), 0)[1], 2, impl)

    def test_space_wraps_around_the_edges(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.ones((6, 6), np.uint8)
                board[2, :] = 0                       # a free ring through both edges
                board[2, 0] = 1                       # the head, on the ring
                self.assertEqual(f["space"](board, 2, 0), 5)

    def test_territory_ties_belong_to_nobody(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.ones((7, 7), np.uint8)     # square, as every board is: the kernels wrap
                board[1] = 0                          # both axes at board.shape[0]
                board[1, 0] = board[1, 4] = 1         # two heads on a ring of 7 cells
                heads = np.array([[1, 0], [1, 4]], np.int32)
                counts = f["territory"](board, heads, np.ones(2, np.bool_))
                # rider 0 owns 1 and 6, rider 1 owns 3 and 5; 2 is two steps from both: nobody's
                np.testing.assert_array_equal(counts, [2, 2])
                np.testing.assert_array_equal(counts, brute_territory(board, heads, np.ones(2, np.bool_)))

    def test_window_puts_the_heading_up(self):
        for impl, f in IMPLS.items():
            with self.subTest(impl=impl):
                board = np.zeros((9, 9), np.uint8)
                board[4, 6] = 1                       # two cells east of (4, 4)
                w = f["window"](board, 4, 4, 1, 5)    # facing east
                self.assertEqual(w[0, 2], 1)          # straight ahead, two rows up
                self.assertEqual(int(w.sum()), 1)
                w = f["window"](board, 4, 4, 0, 5)    # facing north: the cell is to the right
                self.assertEqual(w[2, 4], 1)


if __name__ == "__main__":
    unittest.main()
