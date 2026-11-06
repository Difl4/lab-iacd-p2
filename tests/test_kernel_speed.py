"""The flood fills stay faster than the same BFS wrapping with `%`.

`%` by a size known only at run time is an integer division, done twice per neighbour; wrapping by
comparison gives the same cells. Measured in experiments/2026-11-04-bitboards: 2x on space, 1.4-1.8x
on territory. The thresholds here sit well below that, so a busy machine does not fail them; a return
to `%` does. Results are not compared here: tests/test_twins.py does that.
"""

import time
import unittest

import numpy as np

from tron.encoding import DC, DR

try:
    from tron.optimized._jit import njit
    from tron.optimized.features import nb_space, nb_territory
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


if HAVE_NUMBA:
    @njit
    def modulo_space(board, r, c):
        n = board.shape[0]
        seen = np.zeros((n, n), np.bool_)
        qr = np.empty(n * n, np.int32)
        qc = np.empty(n * n, np.int32)
        seen[r, c] = True
        qr[0] = r
        qc[0] = c
        head, tail, count = 0, 1, 0
        while head < tail:
            cr, cc = qr[head], qc[head]
            head += 1
            for k in range(4):
                nr = (cr + DR[k]) % n
                nc = (cc + DC[k]) % n
                if not seen[nr, nc] and board[nr, nc] == 0:
                    seen[nr, nc] = True
                    count += 1
                    qr[tail] = nr
                    qc[tail] = nc
                    tail += 1
        return count

    @njit
    def modulo_territory(board, heads, alive):
        n = board.shape[0]
        R = alive.shape[0]
        dist = np.full((n, n), -1, np.int32)
        owner = np.full((n, n), -1, np.int32)
        qr = np.empty(n * n + R, np.int32)
        qc = np.empty(n * n + R, np.int32)
        tail = 0
        for i in range(R):
            if alive[i]:
                r, c = heads[i, 0], heads[i, 1]
                dist[r, c] = 0
                owner[r, c] = i if owner[r, c] == -1 else -2
                qr[tail] = r
                qc[tail] = c
                tail += 1
        head = 0
        while head < tail:
            r, c = qr[head], qc[head]
            head += 1
            d = dist[r, c] + 1
            o = owner[r, c]
            for k in range(4):
                nr = (r + DR[k]) % n
                nc = (c + DC[k]) % n
                if board[nr, nc]:
                    continue
                if dist[nr, nc] == -1:
                    dist[nr, nc] = d
                    owner[nr, nc] = o
                    qr[tail] = nr
                    qc[tail] = nc
                    tail += 1
                elif dist[nr, nc] == d and owner[nr, nc] != o:
                    owner[nr, nc] = -2
        counts = np.zeros(R, np.int32)
        for r in range(n):
            for c in range(n):
                if dist[r, c] > 0 and owner[r, c] >= 0:
                    counts[owner[r, c]] += 1
        return counts


def best_time(fn, args, calls=20, repeats=7):
    fn(*args)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


@unittest.skipUnless(HAVE_NUMBA, "Numba is not installed")
class TestFloodFillSpeed(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.board = (rng.random((128, 128)) < 0.02).astype(np.uint8)   # an early-game board
        self.heads = np.array([(r, c) for r, c in rng.integers(0, 128, (14, 2))], np.int32)
        self.board[self.heads[:, 0], self.heads[:, 1]] = 1
        self.alive = np.ones(14, np.bool_)

    def test_space_beats_the_modulo_bfs(self):
        r, c = self.heads[0]
        self.assertEqual(nb_space(self.board, r, c), modulo_space(self.board, r, c))
        ratio = best_time(modulo_space, (self.board, r, c)) / best_time(nb_space, (self.board, r, c))
        self.assertGreater(ratio, 1.4)

    def test_territory_beats_the_modulo_bfs(self):
        args = (self.board, self.heads, self.alive)
        np.testing.assert_array_equal(nb_territory(*args), modulo_territory(*args))
        ratio = best_time(modulo_territory, args) / best_time(nb_territory, args)
        self.assertGreater(ratio, 1.2)


if __name__ == "__main__":
    unittest.main()
