"""The fast net's root-frame cost (13->14 Nov night): a trained foveated net (fovea_train.py .pt) scored on reference set
v2's half B with its EXTERIOR (coarse blocks) seen from the frame the rider had D moves earlier (the search's root), the
exact window and the heads current, for D in DRIFTS; pass at z = 2 and regret on all and decisive positions.

    FOVEA_LAYOUT=u4 python drift_eval.py MODEL.pt [--drifts 0 5 10]
"""
import argparse, glob, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fovea as F  # noqa: E402
import score_v2 as V  # noqa: E402
from agents.mcts.train import train as T  # noqa: E402


def frames_back(files, p, d):
    """For each position (in V.positions' order over these refset files), the rider's head and heading d turns earlier."""
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.rules import nb_step
    out = []
    for f in files:
        r = np.load(f)
        sh = np.load(str(r["source"]))
        moves = sh["moves"].astype(np.int32)
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=128, seed=int(sh["seed"])))
        hist, t = [(heads.copy(), heading.copy())], 0
        need = int(max(r["turn"]))
        while t < need:
            t = nb_step(board, heads, heading, alive, death, t, moves[t])
            hist.append((heads.copy(), heading.copy()))
        for turn, i in zip(r["turn"], r["rider"]):
            hh, hg = hist[max(0, int(turn) - d)]
            out.append((int(hh[int(i), 0]), int(hh[int(i), 1]), int(hg[int(i)])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--drifts", type=int, nargs="+", default=[0, 5, 10])
    a = ap.parse_args()
    d = torch.load(a.model, map_location="cpu")
    p = V.positions("B")
    files = sorted(f for f in glob.glob(str(HERE.parent / "refset" / "*.npz")) if not f.endswith(".tmp.npz"))[1::2]
    fails = np.zeros(p["legal"].shape, bool)
    for m in range(3):
        ok, _ = V.judge(p, np.full(len(p["turn"]), m), 2)
        fails[:, m] = p["legal"][:, m] & ~ok
    dec = fails.any(1)
    layers, width = [], None
    for drift in a.drifts:
        fr = frames_back(files, p, drift)
        w = T._crop(p["window"], 15).reshape(len(p["turn"]), -1).astype(np.float32)
        rows = []
        for k in range(len(p["turn"])):
            c, h = F.features(p["board"][k], p["heads"][k], p["heading"][k], p["alive"][k], int(p["rider"][k]), False, fr[k])
            rows.append(np.concatenate([np.rint(c * 255) / 255, h.astype(np.float16).astype(np.float32)]))
        x = torch.as_tensor(np.concatenate([w, (p["alive_count"] / 17.0)[:, None].astype(np.float32), np.array(rows, np.float32)], 1))
        if width is None:
            width = x.shape[1]
            for hd in d["hidden"]:
                layers += [torch.nn.Linear(width, hd), torch.nn.ReLU()]
                width = hd
            net, pol = torch.nn.Sequential(*layers), torch.nn.Linear(width, 3)
            net.load_state_dict(d["net"]); pol.load_state_dict(d["pol"])
        with torch.no_grad():
            lg = pol(net(x)).numpy()
        ok, reg = V.judge(p, np.where(p["legal"], lg, -1e9).argmax(1), 2)
        print(f"{Path(a.model).name}: exterior from {drift:2d} moves back: decisive pass {ok[dec].mean():.3f} regret "
              f"{reg[dec].mean():.4f} | all pass {ok.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
