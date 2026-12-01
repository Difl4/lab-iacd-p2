"""The team clones (experiments/2026-12-01-exploit): for an opponent, each team's network's probabilities of its next
move. One frozen trunk (the trail CNN trail_recent16: an 11-channel picture of the board from the rider's view, a stem
and dilated residual layers over the whole torus) and one small head per team on the 9x9 patch of trunk features
around the rider's head, turned so its heading points up. Each head was trained on one team's moves in the daily
tournaments (weights/clones.npz, packed by experiments/2026-12-01-exploit/pack_clones.py). The inputs are built
exactly as in training: Voronoi owners (tron.optimized.features.nb_voronoi_owner), every rider's own trail since the
game began, heads and their free next cells.

The trunk sees the whole board (its receptive field covers the torus), so each rider asked costs one full-board pass:
about 35 ms on one CPU core, a few ms on a GPU. A GPU is used when torch finds one that agrees with the CPU.
"""
import os
from pathlib import Path

import numpy as np

from tron.optimized.features import nb_voronoi_owner

WEIGHTS = Path(__file__).resolve().parent / "weights" / "clones.npz"
DILATIONS = (1, 2, 4, 8, 16, 32, 1, 2)
P = 9
DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)
TURNS = (0, -1, 1)


def inputs(owner, trail, occupied, heads, heading, alive):
    """(R, 11, n, n) float32, each rider's channels: its Voronoi cells, others', unreached, ties, occupied, its own
    trail, its head, the other heads, its free next cells, the others', the share of riders alive (of 17)."""
    R, n = alive.shape[0], owner.shape[0]
    x = np.zeros((R, 11, n, n), np.float32)
    anyone = owner >= 0
    nxt = np.zeros((R, n, n), np.float32)
    head = np.zeros((R, n, n), np.float32)
    for i in np.flatnonzero(alive):
        r, c = int(heads[i, 0]), int(heads[i, 1])
        head[i, r, c] = 1
        for t in TURNS:
            h = (int(heading[i]) + t) % 4
            rr, cc = (r + DR[h]) % n, (c + DC[h]) % n
            if not occupied[rr, cc]:
                nxt[i, rr, cc] = 1
    hs, ns = head.sum(0), nxt.sum(0)
    frac = alive.sum() / 17.0
    for i in np.flatnonzero(alive):
        mine = owner == i
        x[i, 0] = mine
        x[i, 1] = anyone & ~mine
        x[i, 2] = owner == -1
        x[i, 3] = owner == -2
        x[i, 4] = occupied
        x[i, 5] = trail == i
        x[i, 6] = head[i]
        x[i, 7] = hs - head[i]
        x[i, 8] = nxt[i]
        x[i, 9] = ns - nxt[i]
        x[i, 10] = frac
    return x


class Bank:
    def __init__(self, path=WEIGHTS, device=None):
        import torch
        z = np.load(path)
        self.teams = [str(t) for t in z["teams"]]
        self.device = device or _device()
        if self.device != "cpu":            # full float32, as trained: TF32 moves the outputs
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32)).to(self.device)
        self.trunk = {k[len("trunk/"):]: t(z[k]) for k in z.files if k.startswith("trunk/")}
        self.heads = [{k: t(z[f"head/{team}/{k}"]) for k in ("conv.0.weight", "conv.0.bias", "conv.2.weight", "conv.2.bias",
                                                              "fc.1.weight", "fc.1.bias", "fc.3.weight", "fc.3.bias")}
                      for team in self.teams]

    def probabilities(self, board, heads, heading, alive, trail, riders):
        """(len(riders), len(teams), 3) float64: each team head's softmax over forward, left, right for each rider
        asked (illegal moves included: the caller restricts them). trail: (n, n) int, the rider that laid each cell
        (-1 none or unknown)."""
        import torch
        import torch.nn.functional as F
        occ = np.asarray(board) != 0
        owner = np.asarray(nb_voronoi_owner(np.ascontiguousarray(board, np.uint8), heads, alive))
        x = inputs(owner, trail, occ, heads, heading, alive)[list(riders)]
        W = self.trunk
        with torch.inference_mode():
            h = torch.from_numpy(x).to(self.device)
            h = F.relu(F.conv2d(F.pad(h, (1, 1, 1, 1), mode="circular"), W["stem/weight"], W["stem/bias"]))
            for k, d in enumerate(DILATIONS):
                h = h + F.relu(F.conv2d(F.pad(h, (d, d, d, d), mode="circular"), W[f"layers/{k}/weight"],
                                        W[f"layers/{k}/bias"], dilation=d))
            h = h.float().cpu().numpy()
            n, half = h.shape[-1], P // 2
            patches = np.empty((len(riders), h.shape[1], P, P), np.float32)
            for j, i in enumerate(riders):
                r, c = int(heads[i, 0]), int(heads[i, 1])
                rr, cc = np.arange(r - half, r + half + 1) % n, np.arange(c - half, c + half + 1) % n
                patches[j] = np.rot90(h[j][:, rr[:, None], cc[None, :]], k=int(heading[i]), axes=(-2, -1))
            f = torch.from_numpy(patches.astype(np.float16).astype(np.float32)).to(self.device)   # stored as float16 in training
            out = np.empty((len(riders), len(self.heads), 3), np.float64)
            for k, H in enumerate(self.heads):
                g = F.relu(F.conv2d(f, H["conv.0.weight"], H["conv.0.bias"], padding=1))
                g = F.relu(F.conv2d(g, H["conv.2.weight"], H["conv.2.bias"], padding=1))
                g = F.relu(F.linear(g.flatten(1), H["fc.1.weight"], H["fc.1.bias"]))
                out[:, k] = torch.softmax(F.linear(g, H["fc.3.weight"], H["fc.3.bias"]), -1).double().cpu().numpy()
        return out


def _device():
    """cuda when torch sees a GPU and a small convolution there agrees with the CPU (1e-4); else cpu. CLONES_DEVICE
    forces one."""
    forced = os.environ.get("CLONES_DEVICE")
    if forced:
        return forced
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        x = torch.ones((1, 3, 8, 8)); w = torch.ones((2, 3, 3, 3))
        a = torch.nn.functional.conv2d(x, w).numpy()
        b = torch.nn.functional.conv2d(x.cuda(), w.cuda()).cpu().numpy()
        return "cuda" if np.allclose(a, b, atol=1e-4) else "cpu"
    except Exception:        # any GPU or driver failure: the CPU, which always works
        return "cpu"
