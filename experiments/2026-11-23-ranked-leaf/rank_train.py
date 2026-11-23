"""A learned leaf trained to ORDER moves (23 Nov, Tiago: pursue the learned leaf honestly). The loop's value head
(fovea_train.py --value-target search) learns each position's value by squared error alone; positions differ far more
than the moves of one position do (sd ~0.17 against gaps of ~0.08), so it ranked the search's sibling moves below a
coin flip, even on its own training rows (0.467 of pairs, 23 Nov). Here the same net (window, alive count, coarse
bands, nearest heads; 256-128) gets, beside that squared error, a pairwise loss on the children of one position
(children.py's rows: the position one turn after each move the search explored, its target that move's search value):
for two siblings whose targets differ by more than GAP, softplus of the wrong-way margin of their logits.

The checkpoint kept is the one that orders the validation games' sibling pairs best: games of the pool held out of
training, never the value gate's held-out games (value_gate.py), which are kept for one final reading.

    FOVEA_LAYOUT=u4 FOVEA_K=8 python rank_train.py OUT.json --pool POOL.txt --children DIR --fdir DIR
        [--val-games 30 --rank-weight 1 --passes 30 --gap 0.08 --seed 0]

POOL.txt: root shards (one game each); DIR/child_<name> its children, FDIR/<name> and FDIR/child_<name> the features.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments" / "2026-11-13-foveated-mlp" / "fovea")]
import fovea as F  # noqa: E402

CROP = 15
GAP = 0.08


def rows(paths, fdir):
    """Inputs as fovea_train.py stores them (bytes: window, alive count, coarse x 255; heads float16), each row's value
    target (the search's root value, the move's value for a child, the outcome when the search left nothing), and
    each row's sibling group (-1 for a root row)."""
    xb, xh, value, group, terr = [], [], [], [], []
    groups = 0
    for p in paths:
        d, f = np.load(p), np.load(Path(fdir) / Path(p).name)
        n = len(d["value"])
        lo = (d["window"].shape[-1] - CROP) // 2
        w = d["window"][:, :, lo:lo + CROP, lo:lo + CROP].reshape(n, -1).astype(np.uint8)
        xb.append(np.concatenate([w, d["alive_count"][:, None].astype(np.uint8),
                                  np.rint(f["coarse"].astype(np.float32) * 255).astype(np.uint8)], 1))
        xh.append(f["heads"].astype(np.float16))
        v, q = d["visits"], d["q"]
        nv = v.sum(1)
        value.append(np.where(nv > 0, (v * q).sum(1) / np.maximum(nv, 1), d["value"]).astype(np.float32))
        terr.append(d["territory"].astype(np.float32) if "territory" in d.files else np.full(n, np.nan, np.float32))
        if Path(p).name.startswith("child_"):
            key = d["turn"].astype(np.int64) * 64 + d["rider"]
            _, g = np.unique(key, return_inverse=True)
            group.append(g + groups)
            groups += int(g.max()) + 1 if n else 0
        else:
            group.append(np.full(n, -1, np.int64))
    return (np.concatenate(xb), np.concatenate(xh), np.concatenate(value), np.concatenate(group), np.concatenate(terr))


def sibling_pairs(value, group, gap=GAP):
    """(a, b, sign) for every two rows of one group whose targets differ by more than gap; sign +1 when a's is higher."""
    a, b = [], []
    idx = np.flatnonzero(group >= 0)
    order = idx[np.argsort(group[idx], kind="stable")]
    g = group[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        m = order[s:e]
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                if abs(value[m[i]] - value[m[j]]) > gap:
                    a.append(m[i]); b.append(m[j])
    a, b = np.array(a, np.int64), np.array(b, np.int64)
    return a, b, np.sign(value[a] - value[b]).astype(np.float32)


def rank_loss(z, a, b, s):
    """Mean softplus(-s (z_a - z_b)): near 0 when every pair is ordered with a margin, log 2 when the net cannot tell."""
    return nn.functional.softplus(-s * (z[a] - z[b])).mean()


def ordering(out, a, b, s):
    """Share of the pairs ordered as the targets are (ties count as wrong, as in value_gate.py)."""
    return float(((out[a] - out[b]) * s > 0).mean()) if len(a) else float("nan")


def logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


class Net(nn.Module):
    """The leaf's logit: the net's, or, hybrid, territory's logit scaled and shifted plus the net's correction (which
    starts at 0: the hybrid starts as territory, on the search's scale once a and b have moved)."""

    def __init__(self, width, hidden=(256, 128), hybrid=False, trunk=None):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.net, self.vh = nn.Sequential(*layers), nn.Linear(width, 1)
        if trunk is not None:          # the move MLP's hidden layers (fovea_root's .npz), frozen: the search computes
            w0, b0, w1, b1 = (torch.as_tensor(np.asarray(trunk[k], np.float32)) for k in ("w0", "b0", "w1", "b1"))
            with torch.no_grad():      # them at a node for its priors, so a value head on them costs ~one dot product
                self.net[0].weight.copy_(w0.T); self.net[0].bias.copy_(b0)
                self.net[2].weight.copy_(w1.T); self.net[2].bias.copy_(b1)
            self.net.requires_grad_(False)
        self.hybrid = hybrid
        if hybrid:
            nn.init.zeros_(self.vh.weight); nn.init.zeros_(self.vh.bias)
            self.a, self.b = nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(()))

    def forward(self, x, territory=None):
        z = self.vh(self.net(x)).squeeze(-1)
        return z + self.a * logit(territory) + self.b if self.hybrid else z


def floats(xb, xh, idx):
    W = 3 * CROP * CROP
    b = xb[idx].float()
    return torch.cat([b[:, :W], b[:, W:W + 1] / 17.0, b[:, W + 1:] / 255.0, xh[idx].float()], 1)


def split(pool, children, val_games):
    """Training and validation shards: the last val_games root shards of the pool, with their children, are held out."""
    roots = [p for p in pool if not Path(p).name.startswith("child_")]
    kids = lambda ps: [str(Path(children) / ("child_" + Path(p).name)) for p in ps
                       if (Path(children) / ("child_" + Path(p).name)).exists()]
    train, val = roots[:len(roots) - val_games], roots[len(roots) - val_games:]
    return train + kids(train), val + kids(val)


@torch.no_grad()
def predict(net, xb, xh, tr, dev, chunk=65536):
    out = []
    for s in range(0, len(xb), chunk):
        i = torch.arange(s, min(s + chunk, len(xb)), device=dev)
        out.append(net(floats(xb, xh, i), tr[i]))
    return torch.cat(out).cpu().numpy()


def train(train_paths, val_paths, fdir, rank_weight, passes, seed, gap=GAP, lr=1e-3, log=print, hybrid=False,
          trunk=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tb, th, tv, tg, tt = rows(train_paths, fdir)
    vb, vh, vv, vg, vt = rows(val_paths, fdir)
    if hybrid and (np.isnan(tt).any() or np.isnan(vt).any()):
        raise ValueError("a hybrid leaf needs every row's territory (children.py writes it since 23 Nov)")
    ta, tbb, ts = sibling_pairs(tv, tg, gap)
    va, vbb, vs = sibling_pairs(vv, vg, gap)
    log(f"train: {len(tv)} rows, {len(ta)} sibling pairs; validation: {len(vv)} rows, {len(va)} pairs")
    T = {k: torch.as_tensor(x, device=dev) for k, x in dict(b=tb, h=th, v=tv, a=ta, bb=tbb, s=ts, t=tt).items()}
    V = {k: torch.as_tensor(x, device=dev) for k, x in dict(b=vb, h=vh, t=vt).items()}
    net = Net(floats(T["b"], T["h"], torch.arange(1, device=dev)).shape[1], hybrid=hybrid, trunk=trunk).to(dev)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=lr)
    roots = np.flatnonzero(vg < 0)
    best, hist = None, []
    for ep in range(passes):
        order = torch.as_tensor(rng.permutation(len(tv)), device=dev)
        half = len(order) // 2
        for part in (order[:half], order[half:]):
            for s0 in range(0, len(part), 1024):
                idx = part[s0:s0 + 1024]
                loss = ((torch.sigmoid(net(floats(T["b"], T["h"], idx), T["t"][idx])) - T["v"][idx]) ** 2).mean()
                if rank_weight and len(ta):
                    k = torch.as_tensor(rng.integers(0, len(ta), 512), device=dev)
                    ab = torch.cat([T["a"][k], T["bb"][k]])
                    z = net(floats(T["b"], T["h"], ab), T["t"][ab])                    # a's logits, then b's
                    loss = loss + rank_weight * rank_loss(z, torch.arange(512, device=dev),
                                                          torch.arange(512, 1024, device=dev), T["s"][k])
                opt.zero_grad(); loss.backward(); opt.step()
            out = predict(net, V["b"], V["h"], V["t"], dev)
            r = {"pairs": ordering(out, va, vbb, vs),
                 "root_corr": float(np.corrcoef(1 / (1 + np.exp(-out[roots])), vv[roots])[0, 1]) if len(roots) > 1 else None}
            hist.append(r)
            log(f"pass {ep + 1}: validation pairs {r['pairs']:.3f}, root correlation {r['root_corr']}")
            if best is None or r["pairs"] > best[0]:
                best = (r["pairs"], {k: v.detach().clone() for k, v in net.state_dict().items()}, r)
    net.load_state_dict(best[1])
    return net, {"train_rows": len(tv), "train_pairs": len(ta), "val_rows": len(vv), "val_pairs": len(va),
                 "best": best[2], "history": hist}


def save(net, report, out):
    sd = net.state_dict()
    torch.save({"net": {k[4:]: v.cpu() for k, v in sd.items() if k.startswith("net.")},
                "vh": {k[3:]: v.cpu() for k, v in sd.items() if k.startswith("vh.")},
                "hidden": [m.out_features for m in net.net if isinstance(m, nn.Linear)],
                "parts": ["coarse", "heads"], "value_target": "search+rank",
                **({"hybrid": {"a": float(net.a), "b": float(net.b)}} if net.hybrid else {})}, str(out)[:-5] + ".pt")
    Path(out).write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--children", required=True)
    ap.add_argument("--fdir", required=True)
    ap.add_argument("--val-games", type=int, default=30)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--gap", type=float, default=GAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hybrid", action="store_true", help="territory's logit, scaled, plus the net's correction")
    ap.add_argument("--trunk", help="a move MLP's .npz: its hidden layers frozen, only the value head trained")
    a = ap.parse_args()
    t0 = time.time()
    tr, va = split(Path(a.pool).read_text().split(), a.children, a.val_games)
    net, report = train(tr, va, a.fdir, a.rank_weight, a.passes, a.seed, a.gap, log=lambda m: print(m, flush=True),
                        hybrid=a.hybrid, trunk=np.load(a.trunk) if a.trunk else None)
    report.update(rank_weight=a.rank_weight, hybrid=a.hybrid, trunk=a.trunk, seed=a.seed, gap=a.gap, seconds=time.time() - t0,
                  val_games=[p for p in va if not Path(p).name.startswith("child_")])
    save(net, report, a.out)
    print(json.dumps(report["best"]))


if __name__ == "__main__":
    main()
