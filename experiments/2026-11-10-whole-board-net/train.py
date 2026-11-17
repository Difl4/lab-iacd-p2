"""Train the whole-board net (plan step 2): sparse whole-board features in a rider's frame, a summed first layer
(NNUE: EmbeddingBag), a small dense head to move probabilities and value.

    python train.py OUT_DIR [--epochs 4] [--per-epoch 1500000] [--hidden 256] [--device cuda]

Features of a sample (game, turn t, rider i): the frame is fixed at turn t0 = t - k (k drawn from 0..DRIFT, as a
search root k moves up the tree): centred on the rider's head at t0 and turned to its heading there (forward = up);
the board is the one at t. Planes: 0 trail or wall, 1 the rider's head, 2 other living riders' heads, 3 the cells
those riders can enter next. Index = plane * 16384 + row * 128 + column. Mirror augmentation flips left/right and
swaps the left/right targets. Policy loss only on full searches of at least 800 iterations (kind 2, or kind
unrecorded with iterations >= 800); the value (place among the riders alive, 0..1) on every sample.

Extra targets (--aux-weight): for horizons of 10, 30 and 100 turns, how the cells free at t end up on the territory
map then: the rider's, another rider's, tied, unreachable by any living head, or filled by then (five shares summing
to 1; the map is the game file's, every 10 turns, so the horizon is rounded down to a multiple of 10).

Reports on validation each epoch and on test at the end: value error against the territory score calibrated on
training samples, and agreement of the net's top move with the search's most visited move.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

N = 128
PLANES = 4
INPUTS = PLANES * N * N
DRIFT = 10
RADIUS = 0                                       # --radius: keep only cells within this many of the frame centre (0: all)
NEAR, FAR_WEIGHT = 7, 1.0                        # --far-weight: cells beyond NEAR of the centre count this much in the sum
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])
TURN = np.array([0, -1, 1])                      # forward, left, right: heading change
HORIZONS = (10, 30, 100)
FATES = ("mine", "other", "tie", "unreachable", "filled")
H = os.path.expanduser("~/lab-iacd-data")


class Games:
    """Every game file, with its trail cells sorted by the turn they were filled (the trail at t is a prefix)."""

    def __init__(self, folder, ids):
        self.g = []
        for gid in ids:
            with np.load(Path(folder) / f"{gid}.npz") as d:
                laid = d["laid"].ravel().astype(np.int32)
                order = np.argsort(np.where(laid >= 0, laid, 1 << 15), kind="stable")
                filled = laid[order] >= 0
                self.g.append(dict(cells=order[filled].astype(np.int32), laid=laid[order][filled].astype(np.int32),
                                   heads=d["heads"].astype(np.int32), heading=d["heading"].astype(np.int32),
                                   alive=d["alive"], laid_grid=laid, vor=d["vor"].reshape(len(d["vor"]), -1)))

    def fates(self, k, t, i):
        """(len(HORIZONS), len(FATES)) shares of the cells free at t."""
        g = self.g[k]
        T = len(g["heads"]) - 1
        laid = g["laid_grid"]
        free = (laid < 0) | (laid > t)
        out = np.zeros((len(HORIZONS), len(FATES)), np.float32)
        for n, h in enumerate(HORIZONS):
            th = 10 * (min(t + h, T) // 10)
            o = g["vor"][min(th // 10, len(g["vor"]) - 1)][free]
            filled = laid[free] <= th
            fate = np.where(filled & (laid[free] >= 0), 4, np.where(o == i, 0, np.where(o >= 0, 1, np.where(o == -2, 2, 3))))
            out[n] = np.bincount(fate, minlength=5) / max(1, len(fate))
        return out

    def features(self, k, t, i, drift, mirror):
        g = self.g[k]
        T = len(g["heads"]) - 1
        t = min(t, T)
        t0 = max(0, t - drift)
        r0, c0 = g["heads"][t0, i]
        h0 = g["heading"][t0, i]
        right = (h0 + 1) % 4

        def place(r, c):
            dr = (r - r0 + N // 2) % N - N // 2
            dc = (c - c0 + N // 2) % N - N // 2
            f = dr * DR[h0] + dc * DC[h0]
            s = dr * DR[right] + dc * DC[right]
            if mirror:
                s = -s
            return ((N // 2 - f) % N) * N + (N // 2 + s) % N

        m = np.searchsorted(g["laid"], t, side="right")
        cells = g["cells"][:m]
        out = [place(cells // N, cells % N)]
        hr, hc = g["heads"][t, i]
        out.append(np.array([N * N + place(hr, hc)]))
        al = g["alive"][t]
        others = [j for j in np.flatnonzero(al) if j != i]
        if others:
            oh = g["heads"][t, others]
            out.append(2 * N * N + place(oh[:, 0], oh[:, 1]))
            nxt = []
            for j, (r, c) in zip(others, oh):
                for m_ in range(3):
                    h = (g["heading"][t, j] + TURN[m_]) % 4
                    rr, cc = (r + DR[h]) % N, (c + DC[h]) % N
                    lg = g["laid_grid"][rr * N + cc]
                    if lg < 0 or lg > t:
                        nxt.append((rr, cc))
            if nxt:
                nx = np.array(nxt)
                out.append(3 * N * N + place(nx[:, 0], nx[:, 1]))
        f = np.concatenate(out).astype(np.int64)
        if RADIUS:
            cell = f % (N * N)
            keep = (np.abs(cell // N - N // 2) <= RADIUS) & (np.abs(cell % N - N // 2) <= RADIUS)
            f = f[keep]
        return f


class Samples(Dataset):
    def __init__(self, games, idx, s, train):
        self.games, self.idx, self.s, self.train = games, idx, s, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, n):
        j = self.idx[n]
        rng = np.random.default_rng() if self.train else np.random.default_rng(j)
        drift = int(rng.integers(0, DRIFT + 1)) if self.train else 0
        mirror = bool(rng.integers(0, 2)) if self.train else False
        f = self.games.features(int(self.s["game"][j]), int(self.s["turn"][j]), int(self.s["rider"][j]), drift, mirror)
        v = self.s["visits"][j].astype(np.float32)
        if mirror:
            v = v[[0, 2, 1]]
        aux = self.games.fates(int(self.s["game"][j]), int(self.s["turn"][j]), int(self.s["rider"][j]))
        return f, v, np.float32(self.s["value"][j]), bool(self.s["policy"][j]), aux


def weights(f):
    """Each feature's weight in the first layer's sum: 1 near the centre, FAR_WEIGHT beyond it (a fixed weight per
    cell, so the sum stays incremental)."""
    cell = f % (N * N)
    near = (np.abs(cell // N - N // 2) <= NEAR) & (np.abs(cell % N - N // 2) <= NEAR)
    return np.where(near, 1.0, FAR_WEIGHT).astype(np.float32)


def collate(batch):
    feats, visits, value, policy, aux = zip(*batch)
    lengths = [len(f) for f in feats]
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    f = np.concatenate(feats)
    return (torch.as_tensor(f), torch.as_tensor(offsets), torch.as_tensor(np.stack(visits)),
            torch.as_tensor(np.array(value)), torch.as_tensor(np.array(policy)), torch.as_tensor(weights(f)),
            torch.as_tensor(np.stack(aux)))


class Net(nn.Module):
    def __init__(self, hidden=256, act="relu"):
        super().__init__()
        self.act = act
        self.first = nn.EmbeddingBag(INPUTS, hidden, mode="sum")
        nn.init.normal_(self.first.weight, 0.0, 0.01)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.l1, self.l2 = nn.Linear(hidden, 32), nn.Linear(32, 32)
        self.policy, self.value = nn.Linear(32, 3), nn.Linear(32, 1)
        self.aux = nn.Linear(32, len(HORIZONS) * len(FATES))

    def forward(self, idx, offsets, w=None):
        a = self.first(idx, offsets, per_sample_weights=w) + self.bias
        a = torch.clamp(a, 0.0, 1.0) if self.act == "clip" else torch.relu(a)    # NNUE's clipped ReLU
        x = torch.relu(self.l2(torch.relu(self.l1(a))))
        self.fates = self.aux(x).view(-1, len(HORIZONS), len(FATES))       # logits; read after a forward
        return self.policy(x), torch.sigmoid(self.value(x)).squeeze(-1)


def fate_loss(logits, target):
    """Cross-entropy per sample, summed over the horizons, minus the target's own entropy (0 when exact)."""
    t = target.clamp(min=1e-6)
    return (target * (torch.log(t) - torch.log_softmax(logits, -1))).sum((-1, -2))


def evaluate(model, loader, dev, cal):
    model.eval()
    se = se_t = n = agree = n_p = aux_ce = 0.0
    targets = []
    with torch.no_grad():
        for idx, off, visits, value, policy, w, aux, terr in loader:
            logits, v = model(idx.to(dev), off.to(dev), w.to(dev))
            aux_ce += float(fate_loss(model.fates.cpu(), aux).sum())
            targets.append(aux)
            v = v.cpu()
            se += float(((v - value) ** 2).sum())
            se_t += float(((torch.clamp(cal[0] * terr + cal[1], 0, 1) - value) ** 2).sum())
            n += len(value)
            p = policy.bool()
            agree += float((logits.cpu().argmax(1)[p] == visits[p].argmax(1)).sum())
            n_p += float(p.sum())
    model.train()
    targets = torch.cat(targets)
    const = float(fate_loss(torch.log(targets.mean(0, keepdim=True).clamp(min=1e-6)).expand_as(targets), targets).mean())
    return {"fates_ce": aux_ce / n, "fates_ce_constant": const, "value_mse": se / n, "territory_mse": se_t / n, "policy_agree": agree / max(1, n_p), "samples": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--samples", default=H + "/wbnet/samples.npz")
    ap.add_argument("--games", default=H + "/rootcnn/games")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-epoch", type=int, default=1_500_000)
    ap.add_argument("--eval", type=int, default=200_000, help="validation / test samples scored")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--radius", type=int, default=0, help="only cells within this many of the head's frame centre")
    ap.add_argument("--aux-weight", type=float, default=0.0, help="weight of the cells' fates in the loss")
    ap.add_argument("--far-weight", type=float, default=1.0, help="weight of cells beyond 7 of the centre")
    ap.add_argument("--act", choices=("relu", "clip"), default="relu")
    ap.add_argument("--lr-first", type=float, default=1.0, help="learning-rate multiplier of the first layer")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log", "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    global RADIUS, FAR_WEIGHT
    RADIUS, FAR_WEIGHT = a.radius, a.far_weight
    d = np.load(a.samples)
    s = {k: d[k] for k in d.files}
    s["policy"] = (s["kind"] == 2) | ((s["kind"] == -1) & (s["iterations"] >= 800))
    t0 = time.time()
    games = Games(a.games, s["games"])
    say(f"{len(s['games'])} games loaded in {time.time() - t0:.0f} s; samples {len(s['value'])}")
    split = s["split"]
    tr = np.flatnonzero(split >= 2)
    rng = np.random.default_rng(0)
    va = rng.permutation(np.flatnonzero(split == 1))[: a.eval]
    te = rng.permutation(np.flatnonzero(split == 0))[: a.eval]
    sub = rng.permutation(tr)[:200_000]
    cal = np.polyfit(s["territory"][sub], s["value"][sub], 1)
    cal = torch.as_tensor(cal.astype(np.float32))

    class WithTerritory(Samples):
        def __getitem__(self, n):
            return (*super().__getitem__(n), np.float32(self.s["territory"][self.idx[n]]))

    def collate_t(batch):
        terr = torch.as_tensor(np.array([b[-1] for b in batch]))
        return (*collate([b[:-1] for b in batch]), terr)

    dev = a.device
    model = Net(a.hidden, a.act).to(dev)
    first = [model.first.weight]
    rest = [p for n_, p in model.named_parameters() if n_ != "first.weight"]
    opt = torch.optim.Adam([{"params": first, "lr": a.lr * a.lr_first}, {"params": rest, "lr": a.lr}])
    val_loader = DataLoader(WithTerritory(games, va, s, False), batch_size=a.batch, num_workers=a.workers,
                            collate_fn=collate_t)
    best = None
    for epoch in range(a.epochs):
        idx = rng.permutation(tr)[: a.per_epoch]
        loader = DataLoader(Samples(games, idx, s, True), batch_size=a.batch, shuffle=False, num_workers=a.workers,
                            collate_fn=collate, persistent_workers=False)
        t0 = time.time()
        for step, (f, off, visits, value, policy, w, aux) in enumerate(loader):
            logits, v = model(f.to(dev), off.to(dev), w.to(dev))
            visits, value, policy = visits.to(dev), value.to(dev), policy.to(dev)
            target = visits / visits.sum(1, keepdim=True).clamp(min=1)
            lp = -(target * torch.log_softmax(logits, 1)).sum(1)
            loss = ((v - value) ** 2).mean() + (lp * policy).sum() / policy.sum().clamp(min=1)
            if a.aux_weight:
                loss = loss + a.aux_weight * fate_loss(model.fates, aux.to(dev)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 200 == 0:
                say(f"epoch {epoch} step {step} loss {loss.item():.4f} {(step + 1) * a.batch / (time.time() - t0):.0f} samples/s")
        r = evaluate(model, val_loader, dev, cal)
        say(f"epoch {epoch} validation: {json.dumps(r)}")
        if best is None or r["value_mse"] + (1 - r["policy_agree"]) < best:
            best = r["value_mse"] + (1 - r["policy_agree"])
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt"))
    test = evaluate(model, DataLoader(WithTerritory(games, te, s, False), batch_size=a.batch, num_workers=a.workers,
                                      collate_fn=collate_t), dev, cal)
    say(f"test: {json.dumps(test)}")
    json.dump({"test": test, "calibration": cal.tolist(), "args": vars(a)}, open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
