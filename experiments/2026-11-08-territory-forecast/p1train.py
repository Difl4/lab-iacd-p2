"""The territory forecast (owner map at several horizons, all riders at once) at one resolution.

    python p1train.py DATA_DIR --res 32 --out runs/r32 [--minutes 40] [--every 20] [--threads 8]

Model: one conv net shared by every rider (rider-symmetric), circular padding (torus), the board's own frame.
Per rider: my/others' Voronoi, ties, unreached, trails, my trail, my head, others' heads, my/others' next cells,
alive/17, each pooled to res x res. A second small net gives "nobody". Logits are a correction on log(current
Voronoi share), zero-initialised, so the untrained model IS the current Voronoi map. Softmax over the living
riders + nobody per block and horizon; target = each block's share at t+h (10, 30, 100, 300) and the end
(cells filled after t, by whom). Split by seed: % 10 == 0 test, == 1 validation (early stop), else train.
Writes model.pt, eval.json (test-set predictions summarised by score in p1score.py), log.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 128
HORIZONS = (10, 30, 100, 300, "end")
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])


def load(data_dir, every):
    samples = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        d = np.load(p)
        vor, laid, who, heads, heading, alive = (d[k] for k in ("vor", "laid", "who", "heads", "heading", "alive"))
        T = heads.shape[0] - 1
        R = alive.shape[1]
        seed = int(d["seed"])
        split = "test" if seed % 10 == 0 else "val" if seed % 10 == 1 else "train"
        final = d["final"]
        for t in range(0, T + 1, every):
            al = alive[t]
            if al.sum() < 2:
                break
            owner = vor[t // 10]
            trail = np.where((laid >= 0) & (laid <= t), who, -1).astype(np.int8)
            tg = np.empty((len(HORIZONS), N, N), np.int8)
            for k, h in enumerate(HORIZONS):
                if h == "end":
                    tg[k] = np.where(laid > t, who, R)
                else:
                    th = min(t + h, T)
                    o = vor[th // 10].astype(np.int16)
                    ok = (o >= 0) & alive[th][np.clip(o, 0, R - 1)]
                    tg[k] = np.where(ok, o, R)
            cells = np.array([(owner == i).sum() for i in range(R)])
            later = {}
            for k in (10, 30):
                if t + k <= T:
                    o = vor[(t + k) // 10]
                    later[k] = np.array([(o == i).sum() if alive[t + k][i] else 0 for i in range(R)])
            prev = np.array([(vor[t // 10 - 1] == i).sum() for i in range(R)]) if t >= 10 else cells
            samples.append(dict(split=split, source=str(d["source"]), seed=seed, t=t, owner=owner, trail=trail,
                                heads=heads[t].astype(np.int64), heading=heading[t].astype(np.int64), alive=al,
                                target=tg, final=final, cells=cells, prev=prev, later=later))
    return samples


def batch_tensors(batch, res):
    """Inputs (B, R, C, r, r), nobody inputs (B, Cn, r, r), base logits (B, R+1, r, r), targets (B, R+1, H, r, r),
    alive (B, R)."""
    f = N // res
    B = len(batch)
    R = batch[0]["alive"].shape[0]
    owner = torch.from_numpy(np.stack([s["owner"] for s in batch]).astype(np.int64)) + 2       # 0 none, 1 tie, 2+ rider
    trail = torch.from_numpy(np.stack([s["trail"] for s in batch]).astype(np.int64)) + 1       # 0 free, 1+ rider
    alive = torch.from_numpy(np.stack([s["alive"] for s in batch]))
    pool = lambda x: F.avg_pool2d(x, f)                                                          # noqa: E731
    v = pool(F.one_hot(owner, R + 2).permute(0, 3, 1, 2).float())                                 # (B, R+2, r, r)
    tr = pool(F.one_hot(trail, R + 1).permute(0, 3, 1, 2).float())
    head = torch.zeros(B, R, N, N)
    nxt = torch.zeros(B, R, N, N)
    for b, s in enumerate(batch):
        for i in np.flatnonzero(s["alive"]):
            r, c = s["heads"][i]
            head[b, i, r, c] = 1
            for turn in (0, -1, 1):
                h = (s["heading"][i] + turn) % 4
                rr, cc = (r + DR[h]) % N, (c + DC[h]) % N
                if s["trail"][rr, cc] < 0:
                    nxt[b, i, rr, cc] = 1
    head = pool(head) * f * f
    nxt = pool(nxt) * f * f
    my_v = v[:, 2:]
    my_tr = tr[:, 1:]
    trails = 1 - tr[:, :1]
    al = alive.float()[:, :, None, None]
    frac = (alive.sum(1).float() / 17)[:, None, None, None].expand(B, 1, res, res)
    rider = lambda x: x[:, None].expand(B, R, *x.shape[1:])                                      # noqa: E731
    x = torch.stack([my_v, my_v.sum(1, keepdim=True) - my_v, rider(v[:, 1:2])[:, :, 0], rider(v[:, 0:1])[:, :, 0],
                     rider(trails)[:, :, 0], my_tr, head, head.sum(1, keepdim=True) - head, nxt,
                     nxt.sum(1, keepdim=True) - nxt, rider(frac)[:, :, 0]], 2) * al[:, :, None]
    xn = torch.cat([v[:, 0:1], v[:, 1:2], trails, head.sum(1, keepdim=True), nxt.sum(1, keepdim=True),
                    my_v.sum(1, keepdim=True), frac], 1)
    base = torch.log(torch.cat([my_v, v[:, 0:1] + v[:, 1:2]], 1) + 1e-3)
    tg = torch.from_numpy(np.stack([s["target"] for s in batch]).astype(np.int64))              # (B, H, N, N)
    tgt = pool(F.one_hot(tg, R + 1).permute(0, 4, 1, 2, 3).flatten(1, 2).float()).view(B, R + 1, len(HORIZONS), res, res)
    return x, xn, base, tgt, alive


def dilations(res, depth=8):
    ds, d = [], 1
    while len(ds) < depth:
        ds.append(d)
        d = d * 2 if d * 2 <= res // 4 else 1
    return ds


class Trunk(nn.Module):
    def __init__(self, cin, cout, res, width):
        super().__init__()
        self.stem = nn.Conv2d(cin, width, 3, padding=1, padding_mode="circular")
        self.layers = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d, padding_mode="circular")
                                    for d in dilations(res))
        self.head = nn.Conv2d(width, cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = F.relu(self.stem(x))
        for layer in self.layers:
            h = h + F.relu(layer(h))
        return self.head(h)


TOTALS = False        # --totals: two more rider channels, its own and the opponents' mean board share


def with_totals(x, alive):
    """x plus, per rider, its total Voronoi share of the board and the living opponents' mean, as flat channels."""
    if not TOTALS:
        return x
    B, R, C, r, _ = x.shape
    mine = x[:, :, 0].mean((-2, -1))                                        # (B, R)
    al = alive.float()
    others = (mine.sum(1, keepdim=True) - mine) / (al.sum(1, keepdim=True) - 1).clamp(min=1)
    extra = torch.stack([mine, others], 2)[:, :, :, None, None].expand(B, R, 2, r, r) * al[:, :, None, None, None]
    return torch.cat([x, extra], 2)


class Forecast(nn.Module):
    def __init__(self, res, width=32):
        super().__init__()
        self.rider = Trunk(11 + 2 * TOTALS, len(HORIZONS), res, width)
        self.nobody = Trunk(7, len(HORIZONS), res, width // 2)

    def forward(self, x, xn, base, alive):
        x = with_totals(x, alive)
        B, R, C, r, _ = x.shape
        lr = self.rider(x.flatten(0, 1)).view(B, R, -1, r, r)
        ln = self.nobody(xn).view(B, 1, -1, r, r)
        logits = torch.cat([lr, ln], 1) + base[:, :, None]
        mask = torch.cat([alive, torch.ones(B, 1, dtype=torch.bool, device=alive.device)], 1)[:, :, None, None, None]
        return logits.masked_fill(~mask, -1e9)                                                  # (B, R+1, H, r, r)


def augment(x, xn, base, tgt):
    k = int(np.random.randint(4))
    flip = bool(np.random.randint(2))
    sr, sc = (int(v) for v in np.random.randint(x.shape[-1], size=2))
    out = []
    for a in (x, xn, base, tgt):
        a = torch.rot90(a, k, (-2, -1))
        if flip:
            a = torch.flip(a, (-1,))
        out.append(torch.roll(a, (sr, sc), (-2, -1)))
    return out


DEVICE = "cpu"
COUNT_LOSS = 0.0      # --count-loss: weight of the rider-totals term


def loss_of(model, batch, res, aug=False):
    x, xn, base, tgt, alive = (t.to(DEVICE) for t in batch_tensors(batch, res))
    if aug:
        x, xn, base, tgt = augment(x, xn, base, tgt)
    logits = model(x, xn, base, alive)
    loss = -(tgt * F.log_softmax(logits, 1)).sum(1).mean()
    if COUNT_LOSS:                       # each rider's predicted total share of the board against its true one
        p = F.softmax(logits, 1)[:, :-1]
        loss = loss + COUNT_LOSS * ((p.mean((-2, -1)) - tgt[:, :-1].mean((-2, -1))) ** 2).sum((1, 2)).mean() * 100
    return loss, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per update (batch x accum = positions per update)")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--init", help="start from these weights (model.pt of an earlier run at the same resolution)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--totals", action="store_true", help="give each rider its own and the opponents' board share")
    ap.add_argument("--count-loss", type=float, default=0.0, help="weight of a loss on each rider's total share")
    a = ap.parse_args()
    global DEVICE, TOTALS, COUNT_LOSS
    DEVICE, TOTALS, COUNT_LOSS = a.device, a.totals, a.count_loss
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log", "a")
    say = lambda *m: (print(*m, file=log, flush=True), print(*m, file=sys.stderr, flush=True))  # noqa: E731
    t0 = time.time()
    data = load(a.data, a.every)
    by = {k: [s for s in data if s["split"] == k] for k in ("train", "val", "test")}
    say(f"res {a.res} samples " + " ".join(f"{k} {len(v)}" for k, v in by.items()) + f" load {time.time() - t0:.0f}s")
    model = Forecast(a.res, a.width).to(DEVICE)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=DEVICE))
        say(f"started from {a.init}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    val = by["val"][:: max(1, len(by["val"]) // 400)]

    def val_loss():
        model.eval()
        with torch.no_grad():
            ls = [loss_of(model, val[i:i + a.batch], a.res)[0].item() for i in range(0, len(val), a.batch)]
        model.train()
        return float(np.mean(ls))

    best = val_loss()
    say(f"untrained (= current Voronoi) val loss {best:.4f}")
    torch.save(model.state_dict(), out / "model.pt")
    start, step, epoch, bad, micro = time.time(), 0, 0, 0, 0
    opt.zero_grad()
    while time.time() - start < a.minutes * 60 and bad < 3:
        order = np.random.permutation(len(by["train"]))
        chunk = max(1, len(order) // 4)                                  # validate 4 times per epoch
        for q in range(0, len(order), chunk):
            for i in range(q, min(q + chunk, len(order)), a.batch):
                loss, _ = loss_of(model, [by["train"][j] for j in order[i:i + a.batch]], a.res, aug=True)
                (loss / a.accum).backward()
                micro += 1
                if micro % a.accum == 0:
                    opt.step()
                    opt.zero_grad()
                    step += 1
                if time.time() - start > a.minutes * 60:
                    break
            vl = val_loss()
            say(f"epoch {epoch} step {step} {time.time() - start:.0f}s train {loss.item():.4f} val {vl:.4f}")
            if vl < best - 1e-4:
                best, bad = vl, 0
                torch.save(model.state_dict(), out / "model.pt")
            else:
                bad += 1
            if time.time() - start > a.minutes * 60 or bad >= 3:
                break
        epoch += 1
    model.load_state_dict(torch.load(out / "model.pt", map_location=DEVICE))
    model.eval()
    # test-set predictions: predicted cells per rider per horizon (and map-weighted current Voronoi)
    rows = []
    f2 = (N // a.res) ** 2
    with torch.no_grad():
        for i in range(0, len(by["test"]), a.batch):
            batch = by["test"][i:i + a.batch]
            x, xn, base, tgt, alive = batch_tensors(batch, a.res)
            p = F.softmax(model(*(t.to(DEVICE) for t in (x, xn, base, alive))), 1).cpu()   # (B, R+1, H, r, r)
            mine = x[:, :, 0]                                              # current Voronoi share per block
            mass = (p[:, :-1].sum((-2, -1)) * f2).numpy()                  # (B, R, H)
            weighted = (torch.minimum(p[:, :-1], mine[:, :, None]).sum((-2, -1)) * f2).numpy()
            truth = (tgt[:, :-1].sum((-2, -1)) * f2).numpy()
            for b, s in enumerate(batch):
                rows.append(dict(source=s["source"], seed=s["seed"], t=s["t"], alive=s["alive"].tolist(),
                                 final=s["final"].tolist(), cells=s["cells"].tolist(), prev=s["prev"].tolist(),
                                 later={str(k): v.tolist() for k, v in s["later"].items()},
                                 mass=mass[b].tolist(), weighted=weighted[b].tolist(), truth=truth[b].tolist()))
    # cost: one forecast for a whole position (all riders), one thread, batch 1
    torch.set_num_threads(1)
    model = model.cpu()
    x, xn, base, _, alive = batch_tensors(by["test"][:1], a.res)
    with torch.no_grad():
        for _ in range(3):
            model(x, xn, base, alive)
        t1 = time.perf_counter()
        for _ in range(10):
            model(x, xn, base, alive)
        ms = (time.perf_counter() - t1) / 10 * 1000
    say(f"best val {best:.4f}; forward, one position (17 riders), one thread: {ms:.2f} ms")
    json.dump(dict(res=a.res, best_val=best, ms_per_position=ms, horizons=[str(h) for h in HORIZONS], rows=rows),
              open(out / "eval.json", "w"))


if __name__ == "__main__":
    main()
