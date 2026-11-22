"""Recurrent (weight-tied) CNN on the whole board (13 Nov, Tiago: straight to the recurrent CNN; the loading may win).
Input planes in the rider's frame (forward up, head at the centre), wrap-around padding (torus):
  exact   the board's cells inside the visible region (radius r around the head), 0 outside;
  coarse  outside the region, each 2x2 block's fullness (never blank); 0 inside;
  vis     1 inside the region;
  heads   the 8 nearest other heads (exact cells).
A stem at full resolution, a stride-2 step to 64x64, then the SAME residual block applied T times, the input planes
recalled (fed in again) at every iteration (the Deep Thinking nets); a local branch on the exact 31x31 window; heads
for the move and the value. Value targets (fovea_train's). Arms:
  fixed7      r = 7 (exact window, coarse beyond), T fixed;
  direct      r = 64 (the whole board exact), T fixed;
  loading     r grows 2, 4, ..., 64 (stage samples each), T grows with r (ceil(r / 2) + 2, at least 4), then the
              whole board; optional --locality: at stage k only positions whose locality_v2 label is <= k.
Checkpoints scored on reference set v2 half A (pass at z = 2; loading: only once the board is whole); best reported on
half B: pass and regret on all and on DECISIVE positions.

    python rcnn_train.py ARM OUT.json --games 100 [--channels 32 --iters 34 --hours 8]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fovea as F  # noqa: E402
import grow_train as G  # noqa: E402
import score_v2 as V  # noqa: E402

N = 128
RADII = tuple(range(2, 65, 2))
_rr, _cc = np.divmod(np.arange(N * N), N)
CHEB = torch.as_tensor(np.maximum(np.abs(_rr - N // 2), np.abs(_cc - N // 2)).reshape(N, N))


def iters_for(r, cap):
    return int(min(cap, max(4, -(-r // 2) + 2)))


def heads_plane(heads):
    """(B, 64) fovea head features -> (B, N, N) plane with the 8 nearest heads (forward/right offsets x 64)."""
    h = heads.float().view(len(heads), 8, 8)
    present = h[:, :, 3] > 0
    row = (N // 2 - torch.round(h[:, :, 0] * 64)).long() % N
    col = (N // 2 + torch.round(h[:, :, 1] * 64)).long() % N
    plane = torch.zeros(len(heads), N * N, device=heads.device)
    idx = row * N + col
    plane.scatter_(1, idx, present.float())
    return plane.view(-1, N, N)


SHIFTS = None


def planes(bits, heads, r):
    global SHIFTS
    if SHIFTS is None or SHIFTS.device != bits.device:
        SHIFTS = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    img = ((bits[:, :, None] >> SHIFTS) & 1).reshape(len(bits), N, N).float()
    vis = (CHEB.to(bits.device) <= r).float()[None].expand(len(bits), N, N)
    coarse = nn.functional.interpolate(nn.functional.avg_pool2d(img[:, None], 2), scale_factor=2)[:, 0]
    return torch.stack([img * vis, coarse * (1 - vis), vis, heads_plane(heads)], 1)


class RCNN(nn.Module):
    def __init__(self, c):
        super().__init__()
        conv = lambda i, o, s=1: nn.Conv2d(i, o, 3, stride=s, padding=1, padding_mode="circular")   # noqa: E731
        self.stem = nn.Sequential(conv(4, c), nn.ReLU(), conv(c, c, 2), nn.ReLU())         # 128 -> 64
        self.pool_in = nn.AvgPool2d(2)
        self.block = nn.Sequential(conv(c + 4, c), nn.ReLU(), conv(c, c))                 # weight-tied, recalls input
        self.local = nn.Sequential(nn.Conv2d(4, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(c, c, 3, stride=2, padding=1), nn.ReLU())     # 31 -> 16
        self.fc = nn.Sequential(nn.Linear(c * 8 * 8 + c * 16 * 16 + 1, 256), nn.ReLU())
        self.policy, self.value = nn.Linear(256, 3), nn.Linear(256, 1)

    def forward(self, x, alive, T):
        z = self.stem(x)
        xin = self.pool_in(x)
        for _ in range(T):
            z = torch.relu(z + self.block(torch.cat([z, xin], 1)))
        g = z[:, :, 28:36, 28:36].flatten(1)                    # the 8x8 cells of the 64x64 grid around the head
        loc = self.local(x[:, :, 49:80, 49:80]).flatten(1)        # the exact 31x31 window
        h = self.fc(torch.cat([g, loc, alive[:, None]], 1))
        return self.policy(h), torch.sigmoid(self.value(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("fixed7", "direct", "loading"))
    ap.add_argument("out")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--iters", type=int, default=34)
    ap.add_argument("--stage", type=int, default=100_000, help="loading: samples per radius step")
    ap.add_argument("--hours", type=float, default=8.0, help="training time after the growth")
    ap.add_argument("--check", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--locality", help="locality_v2 folder: loading selects positions by it (only its games' labelled rows)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    games = (HERE.parent / "curve" / "split" / "pool.txt").read_text().split()[:a.games]
    bits, heads, alive, tgt, val, label = [], [], [], [], [], []
    for g in games:
        d = np.load(HERE / "grow" / Path(g).name)
        rows = np.flatnonzero((d["kind"] == 2) & (d["iterations"] >= 800))
        lab = np.zeros(len(rows), np.int64)
        if a.locality:
            L = np.load(Path(a.locality) / Path(g).name, allow_pickle=True)
            rows, lab = L["index"], np.minimum(L["locality"], len(RADII) - 1)
        bits.append(d["bits"][rows]); heads.append(d["heads"][rows]); alive.append(d["alive_count"][rows] / 17.0)
        tgt.append(G.value_target(d["visits"][rows], d["q"][rows], a.tau)); val.append(d["value"][rows]); label.append(lab)
    B = torch.as_tensor(np.concatenate(bits), device=dev); H = torch.as_tensor(np.concatenate(heads), device=dev)
    A = torch.as_tensor(np.concatenate(alive), dtype=torch.float32, device=dev)
    TG = torch.as_tensor(np.concatenate(tgt), dtype=torch.float32, device=dev)
    VL = torch.as_tensor(np.concatenate(val), dtype=torch.float32, device=dev)
    LAB = np.concatenate(label)
    n = len(LAB)
    halves = {h: V.positions(h) for h in ("A", "B")}
    ref = {h: [torch.as_tensor(x, device=dev) for x in G.ref_inputs(p)] for h, p in halves.items()}
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = RCNN(a.channels).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    @torch.no_grad()
    def picks(h, r, T):
        model.eval()
        bb, hh, al = ref[h]
        lg = np.concatenate([model(planes(bb[k:k + 64], hh[k:k + 64], r), al[k:k + 64], T)[0].cpu().numpy()
                             for k in range(0, len(bb), 64)])
        model.train()
        return np.where(halves[h]["legal"], lg, -1e9).argmax(1)

    def decisive(p):
        fails = np.zeros(p["legal"].shape, bool)
        for m in range(3):
            ok, _ = V.judge(p, np.full(len(p["turn"]), m), 2)
            fails[:, m] = p["legal"][:, m] & ~ok
        return fails.any(1)
    dec = {h: decisive(p) for h, p in halves.items()}

    def score(h, r, T):
        mv = picks(h, r, T)
        ok, reg = V.judge(halves[h], mv, 2)
        p = halves[h]
        return {"hard": float(ok[p["set"] == "hard"].mean()), "random": float(ok[p["set"] == "random"].mean()),
                "decisive": float(ok[dec[h]].mean()), "decisive_regret": float(reg[dec[h]].mean())}, mv

    def train(samples, pool, r, T):
        done = 0
        while done < samples:
            idx = rng.permutation(pool)[: samples - done]
            for s0 in range(0, len(idx), a.batch):
                rows = torch.as_tensor(idx[s0:s0 + a.batch], device=dev)
                lg, v = model(planes(B[rows], H[rows], r), A[rows], T)
                loss = -(TG[rows] * torch.log_softmax(lg, 1)).sum(1).mean() + ((v - VL[rows]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            done += len(idx)

    t0, hist, best = time.time(), [], None
    allrows = np.arange(n)
    if a.arm == "loading":
        for k, r in enumerate(RADII):
            pool = allrows[LAB <= k] if a.locality else allrows
            T = iters_for(r, a.iters)
            if len(pool):
                train(a.stage, pool, r, T)
            if k % 4 == 3:
                s, _ = score("A", r, T); hist.append(("grow", r, T, s))
                print(f"radius {r} T {T}: {len(pool)} eligible; half A decisive pass {s['decisive']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    r = 7 if a.arm == "fixed7" else 64
    T = a.iters
    t1, seen = time.time(), 0
    while time.time() - t1 < a.hours * 3600:
        train(a.check, allrows, r, T)
        seen += a.check
        s, _ = score("A", r, T)
        hist.append(("full", seen, s))
        m = s["decisive"]
        print(f"{a.arm} {seen} samples on the final input: half A pass hard {s['hard']:.3f} random {s['random']:.3f} decisive "
              f"{s['decisive']:.3f} regret {s['decisive_regret']:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if best is None or m > best[0]:
            best = (m, {k_: v.detach().clone() for k_, v in model.state_dict().items()})
            torch.save(best[1], a.out[:-5] + ".pt")
            model.eval()
            sB, mvB = score("B", r, T)
            model.train()
            json.dump({"arm": a.arm, "games": a.games, "positions": int(n), "channels": a.channels, "iters": T,
                       "samples_final": seen, "best_A_decisive": m, "B": sB, "history": hist,
                       "seconds": time.time() - t0}, open(a.out, "w"), indent=1)
    print(open(a.out).read()[:400], flush=True)


if __name__ == "__main__":
    main()
