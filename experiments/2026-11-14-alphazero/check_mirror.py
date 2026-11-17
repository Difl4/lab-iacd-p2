"""The trainer's mirror (flip about the head's column, facing right <-> left planes, policy left <-> right) equals
the frame of the position mirrored about the rider's line of travel. Must print OK."""
import numpy as np, torch
from net import frames
rng = np.random.default_rng(1)
bad = tot = 0
for t in range(300):
    n = int(rng.choice([16, 32])); R = 4
    board = (rng.random((n, n)) < 0.25).astype(np.uint8)
    heads = rng.integers(0, n, (R, 2)).astype(np.int32); heading = rng.integers(0, 4, R).astype(np.int64)
    alive = np.ones(R, bool)
    T = lambda a: torch.as_tensor(a)[None]
    x, idx = frames(T(board), T(heads), T(heading), T(alive), torch.tensor([0]), torch.tensor([0]))
    idx = idx[0].numpy().reshape(n, n)
    # mirrored position: the cell at frame (fr, fc) takes the content of frame (fr, n - fc)
    fc_m = (n - np.arange(n)) % n
    B2 = np.zeros_like(board)
    B2.ravel()[idx.ravel()] = board.ravel()[idx[:, fc_m].ravel()]
    H2, h2 = heads.copy(), heading.copy()
    for j in range(1, R):
        fr, fc = np.argwhere(idx == heads[j, 0] * n + heads[j, 1])[0]
        r, c = divmod(int(idx[fr, (n - fc) % n]), n); H2[j] = (r, c)
        rel = (heading[j] - heading[0]) % 4
        h2[j] = (heading[0] + (-rel) % 4) % 4
    x2, _ = frames(T(B2), T(H2), T(h2), T(alive), torch.tensor([0]), torch.tensor([0]))
    xm = x.flip(-1).roll(1, -1)[:, [0, 1, 2, 5, 4, 3, 6]]
    bad += not torch.equal(xm, x2); tot += 1
print(f"mirror: {tot} positions, {bad} wrong ->", "OK" if bad == 0 else "FAIL")
