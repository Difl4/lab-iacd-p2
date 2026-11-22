"""How good is the root CNN's "end" forecast (which rider eventually fills each free cell, train.py's target) on the
final borders compared with the rest? Held-out games (test split), every 50 turns: over the cells free at t, the
forecast's most likely filler against the real one, and the mean log-probability of the real one, for border cells
(a free 4-neighbour is eventually filled by someone else) and interior cells, by game phase.

    python border_eval.py [--games 60] [--every 50]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(DEPS / "2026-11-10-root-cnn")]

import contexts as C  # noqa: E402
from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
from cutgate import position  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
PHASES = ((0, 200), (200, 400), (400, 600), (600, 10**6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--model", default=H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, feats = C.load(a.model, dev)
    horizons = [h for h in T.HORIZONS if h != "end" and h >= 30]
    acc = {(h, p, k): [0, 0, 0.0] for h in horizons for p in range(len(PHASES)) for k in ("border", "interior")}
    games = 0
    for f in sorted(Path(H, "rootcnn/games").glob("*.npz")):
        d = dict(np.load(f))
        if int(d["seed"]) % 10 != 0:
            continue
        games += 1
        if games > a.games:
            break
        laid, who, alive = d["laid"], d["who"], d["alive"]
        R = alive.shape[1]
        T_ = len(alive) - 1
        for t in range(0, T_, a.every):
            if alive[t].sum() < 3:
                break
            pos = position(d, t)
            x, xn, base, _, al = (v.to(dev) for v in T.batch_tensors([pos], T.N))
            with torch.no_grad():
                pall = torch.softmax(model(x, xn, base, al), 1)[0].cpu().numpy()        # (R+1, H, n, n)
            ph = next(k for k, (lo, hi) in enumerate(PHASES) if lo <= t < hi)
            for h in horizons:
                th = min(t + h, T_)                       # train.py's target: the Voronoi owner at t + h, alive
                o = d["vor"][th // 10].astype(np.int16)
                ok = (o >= 0) & alive[th][np.clip(o, 0, R - 1)]
                target = np.where(ok, o, R)
                free = o != -1                            # a cell in some territory or tied then (not trail)
                free &= ~((laid >= 0) & (laid <= th))
                border = np.zeros_like(free)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nb = np.roll(np.roll(target, dr, 0), dc, 1)
                    nfree = np.roll(np.roll(free, dr, 0), dc, 1)
                    border |= free & nfree & (nb != target)
                p = pall[:, T.HORIZONS.index(h)]
                pred = p.argmax(0)
                for name, m in (("border", border), ("interior", free & ~border)):
                    tg = target[m]
                    acc[(h, ph, name)][0] += int((pred[m] == tg).sum())
                    acc[(h, ph, name)][1] += int(m.sum())
                    idx = np.flatnonzero(m)
                    acc[(h, ph, name)][2] += float(np.log(np.maximum(p[tg, idx // T.N, idx % T.N], 1e-9)).sum())
    out = {"games": games - (1 if games > a.games else 0)}
    for (h, ph, name), (hit, n, ll) in acc.items():
        if n:
            out[f"h{h} t{PHASES[ph][0]}+ {name}"] = {"accuracy": round(hit / n, 3), "logp": round(ll / n, 3), "cells": n}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
