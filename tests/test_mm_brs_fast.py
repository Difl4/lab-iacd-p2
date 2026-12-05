"""agents/mm_brs_fast searches exactly as agents/mm_brs: same move, value and remembered best branches at every
fixed depth of the iterative deepening, on positions of real games; and it leaves the caller's board untouched."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_brs import search as brs
from agents.mm_brs_fast import search as fast
from agents.mm_paranoid.search import nearest_opponents
from tron.encoding import from_game
from tron.engine import MOVES, TronGame


def positions(riders, size, count, seed, max_turns=None):
    """`count` positions of random-but-safe games, each stopped at a random turn with us and an opponent alive."""
    rng = np.random.default_rng(seed)
    out, g = [], 0
    while len(out) < count:
        game = TronGame(riders, size, seed=seed + g)
        g += 1
        stop = int(rng.integers(2, max_turns or 2 * size))
        for _ in range(stop):
            if game.over:
                break
            board, heads, heading, alive, _ = from_game(game)
            moves = {}
            for r in game.alive:
                safe = [m for m in range(3) if _free(board, heads, heading, r.index, m)]
                moves[r.index] = MOVES[int(rng.choice(safe))] if safe else "forward"
            game.step(moves)
        board, heads, heading, alive, _ = from_game(game)
        if not game.over and alive[0]:
            out.append((board, heads, heading, alive))
    return out


def _free(board, heads, heading, i, move):
    from tron.encoding import DC, DR, TURN
    n = board.shape[0]
    h = (heading[i] + TURN[move]) % 4
    return board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0


def state_of(board, heads, heading, alive, me=0):
    """The search state agents/mm_brs's policy builds."""
    team = nearest_opponents(heads, alive, me, board.shape[0], len(alive))
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    return (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), heads[others])


class MmBrsFast(unittest.TestCase):

    def check(self, cases, max_depth):
        compared = 0
        with mock.patch.object(brs.base, "deadline", np.inf):
            for k, (board, heads, heading, alive) in enumerate(cases):
                if not alive[0] or alive.sum() < 2:
                    continue
                state = state_of(board, heads, heading, alive)
                before = board.copy()
                brs.best_moves.clear()
                fast.clear()
                for depth in range(1, max_depth + 1):
                    with self.subTest(case=k, depth=depth):
                        expected = brs.search(state, depth)
                        got = fast.search(state, depth)
                        self.assertEqual(got[0], expected[0])
                        self.assertEqual(got[1], expected[1])
                        self.assertEqual(fast.remembered(), brs.best_moves)
                np.testing.assert_array_equal(board, before)
                compared += 1
        self.assertGreater(compared, 0)

    def test_same_search_as_mm_brs_on_small_boards(self):
        self.check(positions(4, 12, 12, seed=100), max_depth=3)
        self.check(positions(6, 16, 8, seed=200), max_depth=2)

    def test_same_search_as_mm_brs_on_the_tournament_board(self):
        self.check(positions(3, 128, 3, seed=300, max_turns=80), max_depth=2)

    def test_same_search_and_memory_with_16_riders(self):
        """The staff's games have up to 16 riders: 45 replies at an opponents' node, each with its own place."""
        self.check(positions(16, 24, 6, seed=160, max_turns=12), max_depth=2)

    def test_same_move_and_value_beyond_the_remembered_riders(self):
        """With more riders than the table holds, the replies past its edge are searched but not remembered."""
        cases = positions(18, 24, 4, seed=180, max_turns=6)
        self.assertTrue(any(3 * (c[3].sum() - 1) > fast.WIDTH for c in cases))
        with mock.patch.object(brs.base, "deadline", np.inf):
            for case in cases:
                state = state_of(*case)
                brs.best_moves.clear()
                fast.clear()
                for depth in (1, 2):
                    self.assertEqual(fast.search(state, depth)[1], brs.search(state, depth)[1])

    def test_out_of_time_raises_like_mm_brs(self):
        board, heads, heading, alive = positions(4, 12, 1, seed=400)[0]
        state = state_of(board, heads, heading, alive)
        with mock.patch.object(fast.base, "deadline", 0.0):
            fast.clear()
            with self.assertRaises(fast.base.OutOfTime):
                fast.search(state, 2)


if __name__ == "__main__":
    unittest.main()
