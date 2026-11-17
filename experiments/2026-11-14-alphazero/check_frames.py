"""Checks before any self-play (all must print OK):
1. frames: for random positions on several board sizes, the frame cell of each move (net.move_cells) is the board
   cell nb_step moves the rider into, and the head sits at the frame's centre;
2. the other heads appear in the frame at their board cells, in the plane of their relative heading;

"""
import numpy as np
import torch

import game as G
from net import frames, move_cells

rng = np.random.default_rng(0)
bad = checked = 0
for n in (16, 32, 48):
    for t in range(200):
        R = int(rng.integers(2, 6))
        board = (rng.random((n, n)) < 0.2).astype(np.uint8)
        heads = rng.integers(0, n, (R, 2)).astype(np.int32)
        heading = rng.integers(0, 4, R).astype(np.int8)
        alive = rng.random(R) < 0.8
        alive[0] = True
        T = lambda a: torch.as_tensor(a)[None]   # noqa: E731
        for i in np.flatnonzero(alive):
            x, idx = frames(T(board), T(heads), T(heading.astype(np.int64)), T(alive), torch.tensor([0]), torch.tensor([int(i)]))
            idx = idx[0].numpy()
            centre = (n // 2) * n + n // 2
            ok = idx[centre] == heads[i, 0] * n + heads[i, 1]
            for m, cell in enumerate(move_cells(n)):
                b, h, hd = board.copy(), heads.copy(), heading.copy()
                al, de = np.zeros(R, np.bool_), np.full(R, -1, np.int32)
                al[i] = True
                mv = np.zeros(R, np.int32); mv[i] = m
                G.nb_step(b, h, hd, al, de, 0, mv)
                ok &= idx[cell] == h[i, 0] * n + h[i, 1]
            xf = x[0].view(7, -1).numpy()
            ok &= np.array_equal(xf[0], board.ravel()[idx].astype(np.float32))
            for j in np.flatnonzero(alive):
                if j == i:
                    continue
                rel = (int(heading[j]) - int(heading[i])) % 4
                where = np.flatnonzero(idx == heads[j, 0] * n + heads[j, 1])[0]
                ok &= xf[2 + rel, where] == 1
            ok &= abs(xf[6, 0] - alive.sum() / 16) < 1e-6
            bad += not ok; checked += 1
print(f"frames: {checked} frames, {bad} wrong ->", "OK" if bad == 0 and checked > 1000 else "FAIL")
