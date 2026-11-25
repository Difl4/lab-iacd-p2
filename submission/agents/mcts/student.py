"""The student as the search's leaf value: a small MLP over the leaf seen from our rider (the foveated u4 input of
experiments/2026-11-17-student) plus a context computed at the root by the root CNN, giving our final place among
the riders alive at the leaf. A weights file (that experiment's export.py) holds the layers, the context's
standardisation and the coarse layout.

Input, in the order trained: the 15x15 rotated window (trails, opponent heads, cells opponents can enter next), the
riders alive / 17, the board 8-64 Chebyshev steps away in 4x4 blocks of the ROOT's frame (how full each block is),
the 8 nearest other heads (forward and right offsets / 64, distance / 128, present, relative heading one-hot),
the leaf's territory facts (agents.mcts.value.value_features, BASIC; students trained with --facts), the
standardised context. Everything that does not change inside the search (the context, and the coarse blocks as
they are at the root) is summed into the first layer once per move (`root_base`); a leaf adds only the window, the
heads, the alive count and the blocks of the cells filled since the root.
"""

import numpy as np

from submission.tron.optimized._jit import njit
from submission.tron.optimized.features import nb_rider_window
from submission.agents.mcts.value import value_features

N = 128
WINDOW = 15
K = 8                       # nearest heads
FINAL = 2                   # value outputs: place at t+100, at t+300, final; the search scores the final place
DR = np.array([-1, 0, 1, 0], np.int64)
DC = np.array([0, 1, 0, -1], np.int64)


def load_student(path):
    """(w1t (inputs, 256), b1, w2t (256, 128), b2, wv (128,), bv (1,), band_idx (N*N,), band_count, mu, sd, fmu,
    fsd) from an export.py file; fmu/fsd empty for a student without the leaf facts."""
    with np.load(path) as d:
        f32 = lambda k: np.ascontiguousarray(d[k], np.float32)            # noqa: E731
        facts = ("fmu" in d.files) and len(d["fmu"]) > 0
        return (f32("w1t"), f32("b1"), f32("w2t"), f32("b2"), f32("wv"), f32("bv"),
                np.ascontiguousarray(d["band_idx"], np.int64), f32("band_count"), f32("mu"), f32("sd"),
                f32("fmu") if facts else np.zeros(0, np.float32), f32("fsd") if facts else np.ones(0, np.float32))


@njit
def frame_place(r0, c0, h0):
    """For every board cell (row-major), its index in the frame of a head at (r0, c0) heading h0 (fovea.frame_of)."""
    right = (h0 + 1) % 4
    out = np.empty(N * N, np.int64)
    for r in range(N):
        dr = (r - r0 + N // 2) % N - N // 2
        for c in range(N):
            dc = (c - c0 + N // 2) % N - N // 2
            f = dr * DR[h0] + dc * DC[h0]
            s = dr * DR[right] + dc * DC[right]
            out[r * N + c] = ((N // 2 - f) % N) * N + (N // 2 + s) % N
    return out


def offsets(w):
    """First-layer input offsets: window, alive, coarse, heads, context."""
    coarse = w[7].shape[0]
    a = 3 * WINDOW * WINDOW
    return a, a + 1, a + 1 + coarse, a + 1 + coarse + 8 * K


@njit
def root_base(board, place, ctx, w):
    """The first layer's bias plus what stays fixed in the search: the root's coarse blocks and the context."""
    w1t, b1, band_idx, band_count, mu, sd = w[0], w[1], w[6], w[7], w[8], w[9]
    a = 3 * WINDOW * WINDOW
    coarse0 = a + 1
    ctx0 = a + 1 + band_count.shape[0] + 8 * K + w[10].shape[0]
    h = b1.astype(np.float32).copy()
    filled = np.zeros(band_count.shape[0], np.float32)
    for cell in range(N * N):
        if board[cell // N, cell % N] != 0:
            k = band_idx[place[cell]]
            if k >= 0:
                filled[k] += 1
    for k in range(band_count.shape[0]):
        if filled[k] > 0:
            x = np.float32(filled[k] / band_count[k])
            h += x * w1t[coarse0 + k]
    for k in range(mu.shape[0]):                  # none for a student trained without the context
        h += np.float32((ctx[k] - mu[k]) / sd[k]) * w1t[ctx0 + k]
    return h


@njit
def leaf_hidden(board, root_board, heads, heading, alive, me, place, base, w, filled=None, n_filled=0):
    """The first layer's pre-activation at a leaf: `base` plus the window, alive count, heads and new blocks. The
    cells filled since the root are the first n_filled of `filled` (row * N + col, as the search records them on its
    way down); without them, a scan of the whole board against root_board finds them (the same cells, ~20 us more)."""
    w1t, band_idx, band_count = w[0], w[6], w[7]
    a = 3 * WINDOW * WINDOW
    coarse0 = a + 1
    heads0 = a + 1 + band_count.shape[0]
    h = base.copy()
    win = np.zeros((3, WINDOW, WINDOW), np.uint8)
    nb_rider_window(board, heads, heading, alive, me, win)
    for c in range(3):
        for i in range(WINDOW):
            for j in range(WINDOW):
                if win[c, i, j] != 0:
                    h += np.float32(win[c, i, j]) * w1t[(c * WINDOW + i) * WINDOW + j]
    n_alive = 0
    for j in range(alive.shape[0]):
        if alive[j]:
            n_alive += 1
    h += np.float32(n_alive / 17.0) * w1t[a]
    if filled is None:
        for cell in range(N * N):                  # cells filled since the root (the board only fills)
            r, c = cell // N, cell % N
            if board[r, c] != 0 and root_board[r, c] == 0:
                k = band_idx[place[cell]]
                if k >= 0:
                    h += np.float32(1.0 / band_count[k]) * w1t[coarse0 + k]
    else:
        for j in range(n_filled):
            k = band_idx[place[filled[j]]]
            if k >= 0:
                h += np.float32(1.0 / band_count[k]) * w1t[coarse0 + k]
    # the nearest other living heads, in our own frame (fovea.features: Manhattan in the frame, stable by index)
    r0, c0, h0 = np.int64(heads[me, 0]), np.int64(heads[me, 1]), np.int64(heading[me])
    right = (h0 + 1) % 4
    R = alive.shape[0]
    fo = np.zeros(R, np.int64)
    so = np.zeros(R, np.int64)
    dist = np.full(R, 1 << 30, np.int64)
    for j in range(R):
        if j == me or not alive[j]:
            continue
        dr = (np.int64(heads[j, 0]) - r0 + N // 2) % N - N // 2
        dc = (np.int64(heads[j, 1]) - c0 + N // 2) % N - N // 2
        fo[j] = dr * DR[h0] + dc * DC[h0]
        so[j] = dr * DR[right] + dc * DC[right]
        dist[j] = abs(fo[j]) + abs(so[j])
    used = np.zeros(R, np.bool_)
    for slot in range(K):
        best = -1
        for j in range(R):
            if dist[j] < (1 << 30) and not used[j] and (best < 0 or dist[j] < dist[best]):
                best = j
        if best < 0:
            break
        used[best] = True
        base_k = heads0 + slot * 8
        h += np.float32(fo[best] / 64) * w1t[base_k]
        h += np.float32(so[best] / 64) * w1t[base_k + 1]
        h += np.float32(dist[best] / 128) * w1t[base_k + 2]
        h += w1t[base_k + 3]
        h += w1t[base_k + 4 + (np.int64(heading[best]) - np.int64(h0)) % 4]
    fmu, fsd = w[10], w[11]
    if fmu.shape[0] > 0:                           # the leaf's territory facts: what says how much space we keep
        f = value_features(board, heads, alive, me, fmu.shape[0])
        f0 = heads0 + 8 * K
        for k in range(fmu.shape[0]):
            h += np.float32((f[k] - fmu[k]) / fsd[k]) * w1t[f0 + k]
    return h


@njit
def student_place(board, root_board, heads, heading, alive, me, place, base, w, filled=None, n_filled=0):
    """Our final place among the riders alive at the leaf (1 best), from the student's value head."""
    h = leaf_hidden(board, root_board, heads, heading, alive, me, place, base, w, filled, n_filled)
    w2t, b2, wv, bv = w[2], w[3], w[4], w[5]
    x = np.maximum(h, np.float32(0))
    y = b2.copy()
    for k in range(x.shape[0]):
        if x[k] != 0:
            y += x[k] * w2t[k]
    y = np.maximum(y, np.float32(0))
    z = bv[0]
    for k in range(y.shape[0]):
        z += y[k] * wv[k]
    return 1.0 / (1.0 + np.exp(-z))


@njit
def student_value(board, root_board, heads, heading, alive, me, n0, place, base, w, filled=None, n_filled=0):
    """The leaf's value on the search's scale (agents.mcts.value.learned_value's conversion)."""
    v = student_place(board, root_board, heads, heading, alive, me, place, base, w, filled, n_filled)
    a = 0
    for i in range(alive.shape[0]):
        if alive[i]:
            a += 1
    better = (1.0 - v) * (a - 1)
    return (n0 - 1 - better) / (n0 - 1)
