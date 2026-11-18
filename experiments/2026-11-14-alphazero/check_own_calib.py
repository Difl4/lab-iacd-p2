"""How well an ownership head predicts each rider's own final region, on games it never trained on: per position,
the predicted area (sum over EMPTY cells of P(mine)) against the empty cells the rider really ended up owning, and
per-cell reliability (cells binned by P(mine): predicted vs observed share). Cells already filled are left out
(their owner is known from the board).

    python check_own_calib.py NET GAMEDIR [--min-seed S] [--rows 20000]
"""
import argparse, sys, tempfile, os
from pathlib import Path

import numpy as np
import torch

import train as T
import selfplay as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("dir"); ap.add_argument("--min-seed", type=int, default=0)
    ap.add_argument("--newer", default=None)   # only games written after this file (e.g. the net itself: never trained on)
    ap.add_argument("--rows", type=int, default=20000); ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    dev = torch.device("cpu")
    net = S.load_net(a.net, dev); net.eval()
    assert hasattr(net, "own"), "the net has no ownership head"
    tmp = Path(tempfile.mkdtemp())
    files = [f for f in Path(a.dir).glob("*.npz") if int(f.stem) >= a.min_seed and (a.newer is None or f.stat().st_mtime > Path(a.newer).stat().st_mtime)]
    for f in files: os.symlink(f.resolve(), tmp / f.name)
    buf = T.Buffer([tmp], 10**9); buf.refresh(); rng = np.random.default_rng(1)
    print(f"{len(buf.games)} games, {buf.total_rows} rows", flush=True)
    pa, ta, P, Y = [], [], [], []
    with torch.no_grad():
        for _ in range(a.rows // a.batch):
            items = buf.sample(a.batch, rng)
            x, *_, cls = T.to_batch(items, dev, rng, None, own=True)
            # the empty cells in the rider's frame: input plane 0 is the walls (net.frames)
            empty = x[:, 0] == 0
            _, _, ol = net(x, with_own=True)
            p = torch.softmax(ol.float(), 1)[:, 0]
            mine = (cls == 0)
            pa.append((p * empty).sum((1, 2)).numpy()); ta.append((mine & empty).sum((1, 2)).numpy())
            P.append(p[empty].numpy()); Y.append(mine[empty].numpy())
    pa, ta, P, Y = map(np.concatenate, (pa, ta, P, Y))
    err = pa - ta
    print(f"rows {len(pa)}: true own empty area mean {ta.mean():.1f}; predicted {pa.mean():.1f}; "
          f"abs error mean {np.abs(err).mean():.1f} (median {np.median(np.abs(err)):.1f}); corr {np.corrcoef(pa, ta)[0, 1]:.3f}")
    base = np.abs(ta - ta.mean()).mean()
    print(f"baseline (always the mean area) abs error {base:.1f}")
    bins = np.linspace(0, 1, 11)
    k = np.clip(np.digitize(P, bins) - 1, 0, 9)
    print("P(mine) bin   cells   predicted  observed")
    for b in range(10):
        m = k == b
        if m.sum(): print(f"{bins[b]:.1f}-{bins[b+1]:.1f}  {m.sum():9d}   {P[m].mean():.3f}     {Y[m].mean():.3f}")
    print(f"cell log-loss {-np.mean(np.where(Y, np.log(np.clip(P, 1e-9, 1)), np.log(np.clip(1 - P, 1e-9, 1)))):.4f}; "
          f"base rate {Y.mean():.3f}")


if __name__ == "__main__":
    main()
