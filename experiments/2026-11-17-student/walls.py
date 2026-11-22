"""The root CNN with a wall head (19 Nov, Tiago: predict the perimeter, compute the area): run5's forecast net, warm
started, plus a head that says for every free cell how the board ends up divided (walls_labels.py): the open-game
frontier (OPEN), dead space (DEAD), or rider r's final region. Trained on run5's own losses (ownership at every
horizon, cuts, races: both kinds of knowledge in one net) plus the wall loss, with the same rotations, flips and
shifts on the wall targets as on the rest.

The head: rider r's region logit from r's own trunk features at the cell (1x1); OPEN and DEAD from the riders'
features pooled (mean and max over the living); a softmax over the living riders, OPEN and DEAD; only cells free at t
are targets.

    python walls.py OUT --games DIR --labels DIR [--init run5.pt] [--minutes 120]
Scored at the end on the test games: the wall head's log-likelihood and accuracy by class and phase, against the
base rates of the training games; and the forecast's own loss, against run5's.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(DEPS / "2026-11-10-root-cnn")]

from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
from walls_labels import DEAD, OPEN  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
PHASES = ((0, 200), (200, 400), (400, 600), (600, 10**6))
IGNORE = -100


class WallHead(nn.Module):
    """per_rider_open (v2, Tiago 19 Nov: whose trail is the direction): OPEN split by the rider that lays the cell;
    rider r's OPEN logit = the pooled OPEN logit - log(living riders) + a second channel of r's own 1x1, so with that
    channel at zero the riders share v1's OPEN equally. Logits then (B, 2R + 1, n, n): regions, OPEN by rider, DEAD."""

    def __init__(self, width, per_rider_open=False):
        super().__init__()
        self.per_rider_open = per_rider_open
        self.rider = nn.Conv2d(width, 2 if per_rider_open else 1, 1)
        self.shared = nn.Conv2d(2 * width, 2, 1)

    def forward(self, h, alive):
        """h (B, R, W, n, n) trunk features, alive (B, R): logits (B, R + 2, n, n), riders then OPEN, DEAD."""
        B, R, W, n, _ = h.shape
        lr = self.rider(h.flatten(0, 1)).view(B, R, -1, n, n).transpose(1, 2).flatten(1, 2)
        a = alive[:, :, None, None, None].float()
        mean = (h * a).sum(1) / a.sum(1).clamp(min=1)
        mx = h.masked_fill(~alive[:, :, None, None, None], -1e4).amax(1)
        ls = self.shared(torch.cat([mean, mx], 1))
        if self.per_rider_open:
            k = a.sum(1).clamp(min=1).log()                                       # (B, 1, 1, 1)
            lr = torch.cat([lr[:, :R], lr[:, R:] + ls[:, :1] - k], 1)
            ls = ls[:, 1:]
        lr = lr.masked_fill(~alive.repeat(1, lr.shape[1] // R)[:, :, None, None], -1e9)
        return torch.cat([lr, ls], 1)


class Net(nn.Module):
    """Forecast + WallHead on the rider trunk's features (the input of its last 1x1)."""

    def __init__(self, res, width, per_rider_open=False):
        super().__init__()
        self.forecast = T.Forecast(res, width)
        self.walls = WallHead(width, per_rider_open)
        self._h = {}
        self.forecast.rider.head.register_forward_hook(lambda m, i, o: self._h.__setitem__("h", i[0]))

    def forward(self, x, xn, base, alive):
        logits = self.forecast(x, xn, base, alive)
        B, R = alive.shape
        h = self._h["h"].view(B, R, -1, *x.shape[-2:])
        return logits, self.walls(h, alive)


def load(games, labels, every):
    """train.load's samples with each game's wall classes attached (the same array object for all its samples)."""
    out = []
    for p in sorted(Path(games).glob("*.npz")):
        lp = Path(labels) / p.name
        if not lp.exists():
            continue
        cls = np.load(lp)["cls"]
        who = np.load(p)["who"]
        samples = one_file(p, every)
        for s in samples:
            s["cls"], s["who"] = cls, who
        out += samples
    return out


def one_file(p, every):
    """train.load for one file (it reads a whole folder)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.symlink(p.resolve(), Path(d) / p.name)
        return T.load(d, every)


def wall_targets(batch, R, per_rider_open=False):
    """(B, n, n) int64: rider r's region -> r, OPEN -> R, DEAD -> R + 1; cells not free at t (and the starting heads)
    ignored. per_rider_open: OPEN laid by rider r -> R + r, DEAD -> 2R."""
    out = []
    for s in batch:
        laid = s["game"][0]
        free = ~((laid >= 0) & (laid <= s["t"]))
        c = s["cls"].astype(np.int64)
        if per_rider_open:
            op, dead = R + s["who"].astype(np.int64), 2 * R
        else:
            op, dead = R, R + 1
        tg = np.where(c >= 0, c, np.where(c == OPEN, op, np.where(c == DEAD, dead, IGNORE)))
        out.append(np.where(free, tg, IGNORE))
    return torch.as_tensor(np.stack(out))


def batch_loss(model, batch, res, aug, wall_weight):
    prepared = T.prepare(batch, res, labels=True)
    x, xn, base, tgt, alive, st, ct, valid, rt = (None if t is None else t.to(T.DEVICE) for t in prepared)
    wt = wall_targets(batch, alive.shape[1], model.walls.per_rider_open).to(T.DEVICE)
    if aug:
        maps = [m for m in (st, ct, rt) if m is not None]
        x, xn, base, tgt, wt, *maps = T.augment(x, xn, base, tgt, wt, *maps)
        rt = maps.pop() if rt is not None else None
        ct = maps.pop() if ct is not None else None
        st = maps.pop() if st is not None else None
    logits, wl = model(x, xn, base, alive)
    own = -(tgt * F.log_softmax(logits, 1)).sum(1).mean()
    loss = own
    fc = model.forecast
    if ct is not None:
        loss = loss + T.CUT * T.cut_loss(fc.cut, ct, valid)
    if rt is not None:
        loss = loss + T.RACE * T.race_loss(fc.race, rt, alive)
    wloss = F.cross_entropy(wl, wt, ignore_index=IGNORE)
    return loss + wall_weight * wloss, own, wloss, wl, wt


def score(model, samples, res, rates):
    """Per phase and class: the wall head's mean log-probability and accuracy, and the base rates' log-probability."""
    acc = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(samples), 4):
            b = samples[i:i + 4]
            _, own, _, wl, wt = batch_loss(model, b, res, False, 1.0)
            lp = F.log_softmax(wl, 1)
            v2 = model.walls.per_rider_open
            R = (wl.shape[1] - 1) // 2 if v2 else wl.shape[1] - 2
            for k, s in enumerate(b):
                ph = next(j for j, (lo, hi) in enumerate(PHASES) if lo <= s["t"] < hi)
                t_ = wt[k]
                m = t_ != IGNORE
                tg = t_[m]
                l = lp[k][:, m].gather(0, tg[None])[0]
                pred = lp[k][:, m].argmax(0)
                if v2:
                    kind = torch.where(tg < R, 0, torch.where(tg < 2 * R, 1, 2))
                    # the v1 reading: OPEN by anyone (the riders' OPEN probabilities summed)
                    p1 = torch.cat([lp[k][:R, m], lp[k][R:2 * R, m].logsumexp(0, keepdim=True),
                                    lp[k][2 * R:, m]], 0)
                    t1 = torch.where(kind == 1, R, torch.where(kind == 2, R + 1, tg))
                    l1 = p1.gather(0, t1[None])[0]
                    mm = kind == 1
                    if mm.any():
                        a = acc.setdefault((ph, "open any"), [0.0, 0, 0, 0.0])
                        a[0] += float(l1[mm].sum()); a[1] += int(mm.sum())
                        a[2] += int((p1.argmax(0)[mm] == t1[mm]).sum())
                        a[3] += float(mm.sum()) * np.log(rates[ph][1])
                else:
                    kind = torch.where(tg < R, 0, torch.where(tg == R, 1, 2))
                for c, name in enumerate(("region", "open", "dead")):
                    mm = kind == c
                    if mm.any():
                        a = acc.setdefault((ph, name), [0.0, 0, 0, 0.0])
                        a[0] += float(l[mm].sum()); a[1] += int(mm.sum()); a[2] += int((pred[mm] == tg[mm]).sum())
                        a[3] += float(mm.sum()) * np.log(rates[ph][c] / (R if c == 0 or (v2 and c == 1) else 1))
                acc.setdefault((ph, "own"), [0.0, 0, 0, 0.0])
                acc[(ph, "own")][0] += float(own); acc[(ph, "own")][1] += 1
    model.train()
    return {f"{PHASES[p][0]}+ {n}": {"logp": round(v[0] / max(1, v[1]), 3), "accuracy": round(v[2] / max(1, v[1]), 3),
                                     "base_logp": round(v[3] / max(1, v[1]), 3), "cells": v[1]}
            for (p, n), v in sorted(acc.items())}


def warm_start(model, v1):
    """A v1 wall model's weights into model: all of v1 as is; for v2 each rider's own OPEN channel starts at zero, so
    the model starts exactly at v1 with OPEN shared equally by the living riders."""
    if not model.walls.per_rider_open:
        model.load_state_dict(v1)
        return
    model.load_state_dict({k: v for k, v in v1.items() if not k.startswith("walls.rider.")}, strict=False)
    w = model.walls
    with torch.no_grad():
        w.rider.weight.zero_(); w.rider.bias.zero_()
        w.rider.weight[:1] = v1["walls.rider.weight"]; w.rider.bias[:1] = v1["walls.rider.bias"]


def base_rates(samples):
    """(phase -> shares of region, open, dead) among the free cells of the training samples."""
    cnt = np.zeros((len(PHASES), 3))
    for s in samples[::7]:
        laid = s["game"][0]
        free = ~((laid >= 0) & (laid <= s["t"]))
        c = s["cls"]
        ph = next(j for j, (lo, hi) in enumerate(PHASES) if lo <= s["t"] < hi)
        cnt[ph] += [(free & (c >= 0)).sum(), (free & (c == OPEN)).sum(), (free & (c == DEAD)).sum()]
    return cnt / cnt.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--games", default=H + "/rootcnn/games")
    ap.add_argument("--labels", default=H + "/student/walls_labels")
    ap.add_argument("--init", default=H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wall-weight", type=float, default=1.0)
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--limit", type=int, default=0, help="(smoke) only this many training samples")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--open-per-rider", action="store_true", help="v2: OPEN split by the rider that lays the cell")
    ap.add_argument("--from-walls", default="", help="warm start from a v1 wall model (model.pt of walls.py)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log", "a")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    T.DEVICE = a.device
    state = torch.load(a.init, map_location=a.device)
    T.heads_of(state)
    model = Net(T.N, 32, a.open_per_rider).to(a.device)
    model.forecast.load_state_dict(state)
    if a.from_walls:
        warm_start(model, torch.load(a.from_walls, map_location=a.device))
    data = load(a.games, a.labels, a.every)
    by = {k: [s for s in data if s["split"] == k] for k in ("train", "val", "test")}
    if a.limit:
        by = {k: v[: a.limit] for k, v in by.items()}
    rates = base_rates(by["train"])
    say(f"samples {', '.join(f'{k} {len(v)}' for k, v in by.items())}; base rates (region, open, dead) by phase "
        f"{np.round(rates, 3).tolist()}")
    say("before: " + json.dumps(score(model, by["test"][:200], T.N, rates)))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(0)
    t0, step = time.time(), 0
    while time.time() - t0 < a.minutes * 60:
        perm = rng.permutation(len(by["train"]))
        for k in range(0, len(perm), a.batch):
            b = [by["train"][j] for j in perm[k:k + a.batch]]
            loss, own, wl, _, _ = batch_loss(model, b, T.N, True, a.wall_weight)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 200 == 0:
                say(f"step {step} loss {loss.item():.4f} ownership {own.item():.4f} walls {wl.item():.4f} "
                    f"{time.time() - t0:.0f}s")
            if time.time() - t0 > a.minutes * 60:
                break
        torch.save(model.state_dict(), out / "model.pt")
    torch.save(model.state_dict(), out / "model.pt")
    res = score(model, by["test"], T.N, rates)
    say("test: " + json.dumps(res))
    json.dump({"test": res, "rates": rates.tolist(), "args": vars(a), "steps": step}, open(out / "result.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
