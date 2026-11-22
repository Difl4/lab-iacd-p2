"""The root CNN's context for the student: run5 (the forecast with the cut and race heads) over every stored game,
every 10 turns (the turns with a stored Voronoi map), one vector per living rider. At play time it would be computed
once per move at the root and stay fixed inside the search; in training a sample at turn t uses the context of turn
10 * floor((t - drift) / 10), up to 9 turns older than its root, as stale as at play.

    python contexts.py OUT_DIR [--games ~/lab-iacd-data/rootcnn/games] [--model run5 step file] [--device cuda]

Per rider (CTX numbers): for each forecast horizon (10, 30, 100, 300, end) the mean forecast on its own territory
(how much of it it keeps) and its forecast cells over the board (x 17 / 16384); for 10, 30 and 100 turns the cut
head's expected lost cells as a share of its territory; its territory now (x 17 / 16384); the trunk's 32 features at
its head and their mean over its territory. Written per game as OUT_DIR/<game>.npz: ctx (turns/10, riders, CTX)
float16, zero for riders not alive.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-10-root-cnn"))
sys.path.insert(0, str(HERE))
from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
from cutgate import position  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
WIDTH = 32
CTX = 2 * len(T.HORIZONS) + len(T.CUT_K) + 1 + 2 * WIDTH


def load(path, device):
    state = torch.load(path, map_location=device)
    T.heads_of(state)
    model = T.Forecast(T.N, WIDTH).to(device)
    model.load_state_dict(state)
    feats = {}
    model.rider.head.register_forward_hook(lambda m, inp, out: feats.__setitem__("h", inp[0]))
    return model.eval(), feats


def contexts(g, model, feats, device, batch=8):
    """(turns/10, R, CTX) for one game (train.load's sample format, via cutgate.position)."""
    alive = g["alive"]
    T_ = len(alive) - 1
    R = alive.shape[1]
    turns = [t for t in range(0, T_ + 1, 10)]
    out = np.zeros((len(turns), R, CTX), np.float32)
    live = [t for t in turns if alive[t].sum() >= 2]
    for b in range(0, len(live), batch):
        ts = live[b:b + batch]
        v = context_rows([position(g, t) for t in ts], model, feats, device)
        for j, t in enumerate(ts):
            ok = alive[t]
            out[t // 10, ok] = v[j, ok]
    return out


def context_rows(positions, model, feats, device):
    """(B, R, CTX) for positions in cutgate.position's form (owner: the Voronoi map, trail: who laid each cell)."""
    return aggregate(forward_maps(positions, model, feats, device), positions, device)


def forward_maps(positions, model, feats, device):
    """The CNN's per-cell maps for positions: forecast shares (B, R, H, n, n), cut losses (B, R, 3, n, n), trunk
    features (B, R, WIDTH, n, n)."""
    R = positions[0]["alive"].shape[0]
    B = len(positions)
    x, xn, base, _, al = (v.to(device) for v in T.batch_tensors(positions, T.N))
    with torch.no_grad():
        p = torch.softmax(model(x, xn, base, al), 1)[:, :R]
        lost = torch.sigmoid(model.cut[:, :, 0::2])
        h = feats["h"].view(B, R, WIDTH, T.N, T.N)
    return p, lost, h


def aggregate(maps, positions, device):
    """The context from per-cell maps, with each position's own territory (owner) and heads: the maps of one
    position can be read with another's territory (leaves.py's re-read)."""
    p, lost, h = maps
    B, R = p.shape[0], p.shape[1]
    scale = 17 / (T.N * T.N)
    with torch.no_grad():
        own = torch.as_tensor(np.stack([s["owner"] for s in positions]).astype(np.int64), device=device)
        m = (own[:, None] == torch.arange(R, device=device)[None, :, None, None]).float()    # (B, R, n, n)
        n_own = m.sum((-2, -1)).clamp(min=1)[..., None]                                   # (B, R, 1)
        hd = torch.as_tensor(np.stack([s["heads"] for s in positions]).astype(np.int64), device=device)
        at_head = h.flatten(-2)[torch.arange(B, device=device)[:, None], torch.arange(R, device=device)[None],
                                :, hd[..., 0] * T.N + hd[..., 1]]                          # (B, R, W)
        return torch.cat([(p * m[:, :, None]).sum((-2, -1)) / n_own, p.sum((-2, -1)) * scale,
                          (lost * m[:, :, None]).sum((-2, -1)) / n_own, m.sum((-2, -1))[..., None] * scale,
                          at_head, torch.einsum("brwxy,brxy->brw", h, m) / n_own], 2).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--games", default=H + "/rootcnn/games")
    ap.add_argument("--model", default=H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", default="", help="only the games of this sample index (student.py's --samples)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, feats = load(a.model, a.device)
    paths = sorted(Path(a.games).glob("*.npz"))
    if a.samples:
        want = set(np.load(a.samples)["games"].tolist())
        paths = [p for p in paths if p.stem in want]
    paths = paths[: a.limit or None]
    t0 = time.time()
    for k, p in enumerate(paths):
        dest = out / p.name
        if dest.exists():
            continue
        ctx = contexts(dict(np.load(p)), model, feats, a.device)
        tmp = out / f".{p.stem}.part"
        with open(tmp, "wb") as fh:
            np.savez(fh, ctx=ctx.astype(np.float16))
        os.replace(tmp, dest)
        if k % 20 == 0:
            print(f"{k + 1}/{len(paths)} games, {time.time() - t0:.0f} s", flush=True)
    print(f"DONE {len(paths)} games in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
