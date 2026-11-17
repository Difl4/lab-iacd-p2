"""Check of the ownership target (train.ownership, train.to_batch own=True) on stored games: in the rider's frame,
(1) the frame centre (the rider's own head) is always class 0 (mine); (2) every trail cell of the input plane has an
owner (class 0/1), bar collision cells; (3) mirroring keeps (1)-(2), so the target moves with the planes.

    python check_own.py GAMES_DIR [--batches 20]
"""
import argparse, sys

import numpy as np
import torch

import train as T

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--batches", type=int, default=20)
a = ap.parse_args()
buf = T.Buffer([a.dir], 200); buf.refresh()
rng = np.random.default_rng(1)
centre_ok = trail_owned = trail = rows = mine_cells = 0
for _ in range(a.batches):
    x, *_, cls = T.to_batch(buf.sample(256, rng), torch.device("cpu"), rng, None, own=True)
    n = x.shape[-1]
    centre_ok += int((cls[:, n // 2, n // 2] == 0).sum()); rows += len(cls)
    tr = x[:, 0] > 0
    trail += int(tr.sum()); trail_owned += int((cls[tr] != 2).sum()); mine_cells += int((cls == 0).sum())
r = {"rows": rows, "centre_mine": centre_ok / rows, "trail_owned": trail_owned / trail,
     "mine_cells_per_row": mine_cells / rows, "games": len(buf.games)}
print(r)
sys.exit(0 if rows >= 1000 and r["centre_mine"] == 1.0 and r["trail_owned"] >= 0.99 else 1)
