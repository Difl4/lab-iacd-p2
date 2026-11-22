"""A store of the joint CNN's maps (19 Nov, Tiago): for every stored game, the wall model (walls.py) run every 10
turns, per rider alive: P(final region), P(dead), P(open), the forecast share at each horizon, the cut losses at
10/30/100 (leaf_feats.CHANNELS' order), as uint8 (x 255), compressed; with --pool 2 at half resolution (2x2 means).
So new leaf features, per-rider variants and the learned territory update can be computed from it without the CNN.
One store per CNN generation (the maps depend on the net); keep the current and the previous one only.

    python map_store.py OUT_DIR GAMES_DIR... [--model walls_run1/model.pt] [--pool 1|2] [--limit N]
        -> OUT_DIR/<game>.npz: turns (K,), alive (K, R), maps (K, R, 11, n/pool, n/pool) uint8
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(DEPS / "2026-11-10-root-cnn")]

from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
import walls as Wm  # noqa: E402
from cutgate import position  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")


def game_store(d, model, pool, every=10, batch=4):
    alive = d["alive"]
    T_, R = len(alive) - 1, alive.shape[1]
    turns = [t for t in range(0, T_ + 1, every) if alive[t].sum() >= 2]
    n = T.N // pool
    out = np.zeros((len(turns), R, 11, n, n), np.uint8)
    for k in range(0, len(turns), batch):
        ts = turns[k:k + batch]
        x, xn, base, _, alv = (v.to("cuda") for v in T.batch_tensors([position(d, t) for t in ts], T.N))
        with torch.no_grad():
            fl, wl = model(x, xn, base, alv)
            pw = torch.softmax(wl, 1)
            pf = torch.softmax(fl, 1)[:, :R]
            lost = torch.sigmoid(model.forecast.cut[:, :, 0::2])
            m = torch.cat([pw[:, :R, None], pw[:, None, R + 1].expand(-1, R, -1, -1)[:, :, None],
                           pw[:, None, R].expand(-1, R, -1, -1)[:, :, None], pf, lost], 2).float()
            if pool > 1:
                B = m.shape[0]
                m = torch.nn.functional.avg_pool2d(m.flatten(0, 2), pool).view(B, R, 11, n, n)
            m = (m.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        for j, t in enumerate(ts):
            al = alive[t]
            out[k + j][al] = m[j][al]
    return np.array(turns, np.int32), alive[turns], out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--model", default=H + "/student/walls_run1/model.pt")
    ap.add_argument("--init", default=H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    ap.add_argument("--pool", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    state = torch.load(a.init, map_location="cuda")
    T.heads_of(state)
    model = Wm.Net(T.N, 32).cuda().eval()
    model.load_state_dict(torch.load(a.model, map_location="cuda"))
    n, size, t0 = 0, 0, time.time()
    for g in a.games:
        for p in sorted(Path(g).glob("*.npz")):
            if a.limit and n >= a.limit:
                break
            dest = out / p.name
            if dest.exists():
                continue
            turns, alive, maps = game_store(dict(np.load(p)), model, a.pool)
            tmp = out / f".{p.stem}.part.npz"
            np.savez_compressed(tmp, turns=turns, alive=alive, maps=maps)
            os.replace(tmp, dest)
            n += 1
            size += dest.stat().st_size
            if n % 25 == 0 or (a.limit and n <= a.limit):
                print(f"{n} games, {size / n / 2**20:.0f} MB per game, {(time.time() - t0) / n:.1f} s per game", flush=True)
    print("DONE", n, f"{size / max(1, n) / 2**20:.0f} MB per game")


if __name__ == "__main__":
    main()
