"""The student leaf reading the cells filled along the path (the search records them) equals the leaf scanning the
whole board for them, on random lines played from stored-like positions (crashes and head-on collisions included)."""
import numpy as np

from agents.mcts import student as S
from agents.mcts.optimized import _record_heads
from tron.optimized.rules import nb_step


def weights(rng, facts=True):
    cin = 3 * 15 * 15 + 1 + 1015 + 64 + (12 if facts else 0)
    idx, count = S_band()
    f = lambda *shape: rng.normal(0, 0.05, shape).astype(np.float32)  # noqa: E731
    return (f(cin, 256), f(256), f(256, 128), f(128), f(128), f(1), idx, count, np.zeros(0, np.float32),
            np.ones(0, np.float32), f(12) if facts else np.zeros(0, np.float32),
            (np.abs(f(12)) + 0.5) if facts else np.ones(0, np.float32))


def S_band():
    """u4's band index (fovea, layout u4: Chebyshev 8-64 in 4x4 blocks), rebuilt here without the fovea module."""
    N = S.N
    fr, fc = np.divmod(np.arange(N * N), N)
    dr, dc = fr - N // 2, fc - N // 2
    d = np.maximum(np.abs(dr), np.abs(dc))
    idx = np.full(N * N, -1, np.int64)
    m = (d >= 8) & (d <= 64)
    key = (dr[m] // 4) * 1000 + (dc[m] // 4)
    uniq, inv = np.unique(key, return_inverse=True)
    idx[np.flatnonzero(m)] = inv
    return idx, np.bincount(inv, minlength=len(uniq)).astype(np.float32)


def free_moves(board, heads, heading, alive, rng):
    """A random free move per rider (any move when none is free): lines that last, with collisions still possible."""
    from tron.encoding import DC, DR, TURN
    n = board.shape[0]
    out = np.zeros(len(alive), np.int32)
    for i in np.flatnonzero(alive):
        ok = [m for m in range(3) if board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                           (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]
        out[i] = ok[rng.integers(len(ok))] if ok else 0
    return out


def test_path_cells_equal_the_full_scan():
    rng = np.random.default_rng(0)
    w = weights(rng)
    assert w[7].shape[0] == 1015
    checked = 0
    for game in range(12):
        n = S.N
        R = 16
        board = np.zeros((n, n), np.uint8)
        heads = rng.integers(0, n, (R, 2)).astype(np.int32)
        heading = rng.integers(0, 4, R).astype(np.int8)
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(R, np.bool_)
        death = np.full(R, -1, np.int32)
        for _ in range(int(rng.integers(0, 120))):                  # a root somewhere in a random game
            nb_step(board, heads, heading, alive, death, 0, free_moves(board, heads, heading, alive, rng))
        if alive.sum() < 2:
            continue
        me = int(np.flatnonzero(alive)[0])
        root = board.copy()
        place = S.frame_place(int(heads[me, 0]), int(heads[me, 1]), int(heading[me]))
        base = S.root_base(root, place, np.zeros(0, np.float32), w)
        b, hd, hg, al = board.copy(), heads.copy(), heading.copy(), alive.copy()
        filled, nf = np.zeros(4096, np.int32), 0
        for _ in range(int(rng.integers(1, 40))):                   # a line below the root
            nb_step(b, hd, hg, al, death, 0, free_moves(b, hd, hg, al, rng))
            nf = _record_heads(hd, al, n, filled, nf)
            if not al[me]:
                break
            scan = S.student_value(b, root, hd, hg, al, me, int(alive.sum()), place, base, w)
            path = S.student_value(b, root, hd, hg, al, me, int(alive.sum()), place, base, w, filled, nf)
            assert abs(scan - path) < 1e-5, (scan, path)
            assert nf == int(np.count_nonzero(b) - np.count_nonzero(root))
            checked += 1
    assert checked >= 100
