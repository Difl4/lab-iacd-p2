"""The window CNN test (13 Nov): every fast net stops near 0.40 on the reference set's hard positions and fits only ~34 %
of its own hard training labels (the MLP sees the window as unrelated numbers). A CNN on the stored 31x31 window (3
planes, 0/1) shares its detectors across the window. Same data, labels and yardstick as fovea_train.py: the first GAMES
pool games, a checkpoint every half pass scored on reference-set half A, the best reported on half B, plus the fit on
its own labels on hard (net1's first choice is not the label) and easy positions, training and validation games.

    python cnn_train.py OUT.json [--games 340 --passes 12 --width 32 --lr 1e-3]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import score_select as SS  # noqa: E402
from refset import first_choice  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402

S, CH = 31, 3
BITS = CH * S * S


def pack(w):
    return np.packbits(w.reshape(len(w), -1), axis=1)


SHIFTS = None


def unpack(p):
    global SHIFTS
    if SHIFTS is None or SHIFTS.device != p.device:
        SHIFTS = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    bits = (p[:, :, None] >> SHIFTS) & 1
    return bits.reshape(len(p), -1)[:, :BITS].float().view(len(p), CH, S, S)


def load(paths, dev):
    sizes = [len(np.load(p)["value"]) for p in paths]
    P = torch.empty((sum(sizes), (BITS + 7) // 8), dtype=torch.uint8, device=dev)
    alive = np.zeros(sum(sizes), np.float32)
    vis, val, mask, n1, at = [], [], [], [], 0
    net1 = load_net(str(HERE.parent / "loop_table/code/agents/mcts/weights/net1.npz"))
    for p in paths:
        d = np.load(p)
        n = len(d["value"])
        P[at:at + n] = torch.as_tensor(pack(d["window"]), device=dev)
        alive[at:at + n] = d["alive_count"] / 17.0
        w = d["window"]
        legal = np.stack([w[:, 0, S // 2 - 1, S // 2] == 0, w[:, 0, S // 2, S // 2 - 1] == 0, w[:, 0, S // 2, S // 2 + 1] == 0], 1)
        n1.append(np.where(legal, first_choice(net1, w, d["alive_count"]), -1e9).argmax(1))
        vis.append(np.concatenate([d["visits"], d["q"]], 1)); val.append(d["value"])
        mask.append(((d["kind"] == 2) & (d["iterations"] >= 800)).astype(np.float32))
        at += n
    return P, alive, np.concatenate(vis), np.concatenate(val).astype(np.float32), np.concatenate(mask), np.concatenate(n1)


class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        c = width
        self.body = nn.Sequential(
            nn.Conv2d(CH, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.ReLU())                 # 31 -> 16 -> 8
        self.fc = nn.Sequential(nn.Linear(2 * c * 8 * 8 + 1, 256), nn.ReLU())
        self.policy, self.value = nn.Linear(256, 3), nn.Linear(256, 1)

    def forward(self, x, alive):
        z = self.fc(torch.cat([self.body(x).flatten(1), alive[:, None]], 1))
        return self.policy(z), torch.sigmoid(self.value(z)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--games", type=int, default=340)
    ap.add_argument("--passes", type=int, default=12)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target", choices=("visits", "value"), default="visits")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--split", default=str(HERE.parent / "curve" / "split"))
    ap.add_argument("--refset", default=str(HERE.parent / "refset"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P, alive, visits, value, pmask, n1 = load(Path(a.split, "pool.txt").read_text().split()[:a.games], dev)
    A = torch.as_tensor(alive, device=dev)
    visits, qv = visits[:, :3], visits[:, 3:]
    t = visits / np.maximum(1, visits.sum(1, keepdims=True))
    if a.target == "value":                       # fovea_train.py's value-weighted target
        ok = visits >= 10
        z = np.where(ok, qv, -np.inf)
        z = z - np.where(ok.any(1, keepdims=True), z.max(1, keepdims=True), 0)
        w = np.where(ok, np.exp(z / a.tau), 0.0)
        single = ok.sum(1) < 2
        t = np.where(single[:, None], t, w / np.maximum(1e-12, w.sum(1, keepdims=True)))
    tp = torch.as_tensor(t, device=dev, dtype=torch.float32)
    V, M = torch.as_tensor(value, device=dev), torch.as_tensor(pmask, device=dev)
    halves = {h: SS.load_positions(a.refset, h) for h in ("A", "B")}
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = CNN(a.width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    @torch.no_grad()
    def logits_of(x, al):
        model.eval()
        out = np.concatenate([model(x[k:k + 4096], al[k:k + 4096])[0].cpu().numpy() for k in range(0, len(x), 4096)])
        model.train()
        return out

    def score(h):
        p = halves[h]
        lg = logits_of(torch.as_tensor(p["window"], dtype=torch.float32, device=dev),
                       torch.as_tensor(p["alive_count"] / 17.0, dtype=torch.float32, device=dev))
        hit = np.where(p["legal"], lg, -1e9).argmax(1) == p["reference"]
        return {s: float(hit[p["set"] == s].mean()) for s in ("hard", "random")}, hit

    best, hist, t0 = None, [], time.time()
    half = len(value) // 2
    for ep in range(a.passes):
        order = rng.permutation(len(value))
        for part in (order[:half], order[half:]):
            for s0 in range(0, len(part), 512):
                idx = torch.as_tensor(part[s0:s0 + 512], device=dev)
                lg, v = model(unpack(P[idx]), A[idx])
                loss = -((tp[idx] * torch.log_softmax(lg, 1)).sum(1) * M[idx]).sum() / M[idx].sum().clamp(min=1) \
                    + ((v - V[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            r, _ = score("A")
            hist.append(r)
            m = (r["hard"] + r["random"]) / 2
            print(f"pass {len(hist) / 2:.1f}: half A hard {r['hard']:.3f} "
                  f"random {r['random']:.3f} ({time.time() - t0:.0f} s)", flush=True)
            if best is None or m > best[0]:
                best = (m, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    torch.save(best[1], a.out[:-5] + ".pt")
    rB, hitB = score("B")

    def fit(Pm, al, vis, pm, nn1, rows):
        rows = rows[pm[rows] > 0]
        lab = vis[rows][:, :3].argmax(1)
        lg = np.concatenate([logits_of(unpack(Pm[torch.as_tensor(rows[k:k + 8192], device=dev)]),
                                       torch.as_tensor(al[rows[k:k + 8192]], device=dev)) for k in range(0, len(rows), 8192)])
        hard = nn1[rows] != lab
        legal_rows = []
        for k in range(0, len(rows), 8192):
            ww = np.unpackbits(Pm[torch.as_tensor(rows[k:k + 8192], device=dev)].cpu().numpy(), axis=1)[:, :BITS]
            ww = ww.reshape(-1, CH, S, S)
            legal_rows.append(np.stack([ww[:, 0, S // 2 - 1, S // 2] == 0, ww[:, 0, S // 2, S // 2 - 1] == 0,
                                        ww[:, 0, S // 2, S // 2 + 1] == 0], 1))
        hit = np.where(np.concatenate(legal_rows), lg, -1e9).argmax(1) == lab
        return {"hard": float(hit[hard].mean()), "easy": float(hit[~hard].mean()), "hard_share": float(hard.mean())}

    sub = np.random.default_rng(1).choice(len(value), min(200_000, len(value)), replace=False)
    res = {"games": a.games, "width": a.width, "params": sum(p.numel() for p in model.parameters()),
           "samples": int(len(value)), "best_A": best[0], "B": rB, "history_A": hist, "seconds": time.time() - t0,
           "fit_train": fit(P, alive, visits, pmask, n1, sub)}
    del P
    vP, valive, vvis, _, vpm, vn1 = load(Path(a.split, "val.txt").read_text().split(), dev)
    res["fit_val"] = fit(vP, valive, vvis, vpm, vn1, np.arange(len(vvis)))
    np.save(a.out[:-5] + "_hitB.npy", hitB)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "history_A"}), flush=True)


if __name__ == "__main__":
    main()
