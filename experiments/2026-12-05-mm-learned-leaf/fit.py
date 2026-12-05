"""Train the minimax leaf (agents.mcts.value's net: calibrated territory + an MLP's correction) on dataset.py's
positions, in NumPy, and write it as a weights file mm_brs_value loads (MM_VALUE).

    python fit.py results/data_d1.npz --out results/nets/v1.npz [--init scratch|warm] [--epochs 30]
    python fit.py results/data_rs1.npz --target search --init warm --from results/nets/v1.npz --out results/nets/rs1.npz

The net is experiments/2026-11-10-leaf-value's Correction: pred = clip(clip(a * x0 + b, 0, 1) + MLP(x), 0, 1), with
x standardised, the MLP 12-256-128-1 (ReLU) and its last layer starting at zero, so before training it is exactly
calibrated territory. Squared error, Adam (lr 1e-3, batches of 4096), as there.
  --init scratch   new standardisation and calibration from the training positions, hidden layers drawn as torch's
                   nn.Linear does, last layer zero
  --init warm      every number (standardisation, calibration, all layers) from --from (default value_basic.npz),
                   training continues from there
--target picks the dataset's column to fit: "target" (the final place, Monte Carlo) or "search" (rootstrap.py's
search value at the position). Held-out games (dataset.py's test column) are never trained on; errors on them are
against the final place, with a 95% interval from resampling held-out games.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from agents.mcts.value import load_value, value_forward  # noqa: E402

VALUE_BASIC = REPO / "agents" / "mcts" / "weights" / "value_basic.npz"
WIN = 10 ** 6                    # agents/mm_paranoid_all's WIN: a won / lost search value


class Net:
    def __init__(self, mu, sd, cal, layers):
        self.mu, self.sd, self.cal = np.asarray(mu, np.float64), np.asarray(sd, np.float64), np.asarray(cal, float)
        self.layers = [(np.array(w, np.float32), np.array(b, np.float32)) for w, b in layers]

    @classmethod
    def scratch(cls, f, y, seed, hidden=(256, 128)):
        rng = np.random.default_rng(seed)
        mu, sd = f.mean(0), f.std(0) + 1e-6
        ca, cb = np.polyfit(f[:, 0], y, 1)
        layers, width = [], f.shape[1]
        for h in hidden:
            bound = 1 / np.sqrt(width)
            layers.append((rng.uniform(-bound, bound, (width, h)), rng.uniform(-bound, bound, h)))
            width = h
        layers.append((np.zeros((width, 1)), np.zeros(1)))
        return cls(mu, sd, [ca, cb], layers)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["mu"], d["sd"], d["cal"][:2], [(d[f"w{k}"], d[f"b{k}"]) for k in (1, 2, 3)])

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, sd=self.sd, cal=np.array(self.cal[:2], np.float64), radius=np.array(0.0),
                 **{f"w{k + 1}": w for k, (w, _) in enumerate(self.layers)},
                 **{f"b{k + 1}": b for k, (_, b) in enumerate(self.layers)})

    def base(self, f):
        return np.clip(self.cal[0] * f[:, 0] + self.cal[1], 0, 1).astype(np.float32)

    def forward(self, f):
        """(prediction, the activations backward needs)."""
        x = ((f - self.mu) / self.sd).astype(np.float32)
        acts = [x]
        for w, b in self.layers[:-1]:
            acts.append(np.maximum(acts[-1] @ w + b, 0))
        w, b = self.layers[-1]
        raw = self.base(f) + (acts[-1] @ w + b)[:, 0]
        return np.clip(raw, 0, 1), (acts, raw)

    def predict(self, f, batch=65536):
        if len(f) == 0:
            return np.zeros(0, np.float32)
        return np.concatenate([self.forward(f[i:i + batch])[0] for i in range(0, len(f), batch)])

    def grads(self, f, y):
        p, cache = self.forward(f)
        return self.backward(cache, 2 * (p - y) / len(y))

    def backward(self, cache, dp):
        """Gradients of the parameters, given the loss's derivative dp by each prediction."""
        acts, raw = cache
        g = (dp * ((raw > 0) & (raw < 1))).astype(np.float32)[:, None]   # through the clip
        out = []
        for k in range(len(self.layers) - 1, -1, -1):
            w, _ = self.layers[k]
            out.append((acts[k].T @ g, g.sum(0)))
            if k:
                g = (g @ w.T) * (acts[k] > 0)
        return out[::-1]


def pair_grads(net, a, b, scale):
    """Gradients of the comparison loss mean(log(1 + exp(-scale * (f(a) - f(b))))): a is the better sibling."""
    p, cache = net.forward(np.concatenate((a, b)))
    z = scale * (p[: len(a)] - p[len(a):])
    s = 1 / (1 + np.exp(np.clip(z, -50, 50)))                  # sigmoid(-z) = -dloss/dz
    dp = np.concatenate((-scale * s, scale * s)) / len(a)
    return net.backward(cache, dp)


def build_pairs(paths, margin, margin_place):
    """(better, worse, held-out) children of pairs.py's positions: two valid moves whose teacher values differ by at
    least `margin` cells (territory teacher) or `margin_place` (a net teacher, on the place scale); a move the teacher
    sees us die after counts against any other; two such, no pair."""
    parts = [_pairs_of(p, margin, margin_place) for p in paths]
    return tuple(np.concatenate([x[k] for x in parts]) for k in range(3))


def _pairs_of(path, margin, margin_place):
    d = np.load(path)
    f, v, ok, test = d["features"].astype(np.float64), d["values"], d["valid"], d["test"]
    if "scale" in d.files and str(d["scale"]) == "place":
        margin = margin_place
    lost = v <= -WIN / 2
    won = v >= WIN / 2
    A, B, T = [], [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        both = ok[:, i] & ok[:, j] & ~(lost[:, i] & lost[:, j]) & ~(won[:, i] & won[:, j])
        for hi, lo in ((i, j), (j, i)):
            keep = both & (v[:, hi] - v[:, lo] >= margin)
            A.append(f[keep, hi])
            B.append(f[keep, lo])
            T.append(test[keep])
    return np.concatenate(A), np.concatenate(B), np.concatenate(T)


def train(net, f, y, epochs, seed, batch=4096, lr=1e-3, report=None, pairs=None, weight=1.0, scale=100.0):
    rng = np.random.default_rng(seed)
    params = [p for wb in net.layers for p in wb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
            t += 1
            gs = [g for gw in net.grads(f[idx], y[idx]) for g in gw]
            if pairs is not None:
                k = rng.integers(0, len(pairs[0]), batch)
                gp = [g for gw in pair_grads(net, pairs[0][k], pairs[1][k], scale) for g in gw]
                gs = [g + weight * h for g, h in zip(gs, gp)]
            for p, g, mk, vk in zip(params, gs, m, v):
                mk *= 0.9
                mk += 0.1 * g
                vk *= 0.999
                vk += 0.001 * g * g
                p -= lr * (mk / (1 - 0.9 ** t)) / (np.sqrt(vk / (1 - 0.999 ** t)) + 1e-8)
        if report:
            report(epoch)
    return net


def held_out(pred, y, seeds, other=None, resamples=2000):
    """Mean squared error on held-out positions, and (with `other`) the difference pred - other with a 95% interval
    from resampling held-out games."""
    err = (pred - y) ** 2
    out = {"error": round(float(err.mean()), 5)}
    if other is not None:
        d = err - (other - y) ** 2
        games, inv = np.unique(seeds, return_inverse=True)
        sums, counts = np.bincount(inv, d), np.bincount(inv)
        rng = np.random.default_rng(0)
        pick = rng.integers(0, len(games), (resamples, len(games)))
        boot = sums[pick].sum(1) / counts[pick].sum(1)
        out["minus_calibrated"] = round(float(d.mean()), 5)
        out["ci"] = [round(float(x), 5) for x in np.percentile(boot, [2.5, 97.5])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="+", help="dataset.py files (concatenated)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", choices=("scratch", "warm"), default="scratch")
    ap.add_argument("--from", dest="source", default=str(VALUE_BASIC))
    ap.add_argument("--target", choices=("target", "search"), default="target")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", nargs="*", default=[], help="pairs.py's files: add the comparison loss on sibling leaves")
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--pair-scale", type=float, default=100.0)
    ap.add_argument("--margin", type=float, default=8.0, help="cells of teacher value a pair must differ by")
    ap.add_argument("--margin-place", type=float, default=0.01, help="the same for a net teacher, in places (0..1)")
    a = ap.parse_args()
    ds = [np.load(x) for x in a.data]
    cat = lambda k: np.concatenate([d[k] for d in ds])                       # noqa: E731
    f, final, test, seeds = cat("features").astype(np.float64), cat("target"), cat("test"), cat("seed")
    y = cat(a.target).astype(np.float32)
    tr = ~test
    if a.target == "search":
        tr &= np.isfinite(y)
    net = Net.scratch(f[tr], y[tr], a.seed) if a.init == "scratch" else Net.load(a.source)
    calib = np.clip(np.polyval(np.polyfit(f[tr, 0], final[tr], 1), f[:, 0]), 0, 1)
    pairs = build_pairs(a.pairs, a.margin, a.margin_place) if a.pairs else None

    def agreement():
        """Share of held-out pairs the net orders as the teacher does (ties count half)."""
        if pairs is None:
            return None
        pa, pb = net.predict(pairs[0][pairs[2]]), net.predict(pairs[1][pairs[2]])
        return round(float(np.mean((pa > pb) + 0.5 * (pa == pb))), 4)

    def report(epoch):
        if epoch % 5 == 4 or epoch == a.epochs - 1:
            e = held_out(net.predict(f[test]), final[test], seeds[test])["error"]
            print(f"  epoch {epoch + 1}: held-out error {e}, pair agreement {agreement()}", flush=True)

    before = net.predict(f[test])
    agree_before = agreement()
    train(net, f[tr], y[tr], a.epochs, a.seed, report=report,
          pairs=None if pairs is None else (pairs[0][~pairs[2]], pairs[1][~pairs[2]]), weight=a.pair_weight,
          scale=a.pair_scale)
    net.save(a.out)
    pred = net.predict(f[test])
    w = load_value(a.out)
    rows = np.flatnonzero(test)[:: max(1, int(test.sum()) // 2000)]
    ours = np.array([value_forward(w, f[i]) for i in rows])
    check = float(np.abs(ours - net.predict(f[rows])).max())
    summary = {"data": a.data, "out": a.out, "init": a.init, "from": a.source if a.init == "warm" else None,
               "target": a.target, "epochs": a.epochs, "train": int(tr.sum()), "test": int(test.sum()),
               "test_games": int(len(np.unique(seeds[test]))),
               "calibrated": held_out(calib[test], final[test], seeds[test]),
               "before": held_out(before, final[test], seeds[test], calib[test]),
               "after": held_out(pred, final[test], seeds[test], calib[test]),
               "search_forward_max_difference": check}
    if pairs is not None:
        ta, tb = pairs[0][pairs[2]], pairs[1][pairs[2]]
        summary.update(pairs=a.pairs, pair_weight=a.pair_weight, pair_scale=a.pair_scale, margin=a.margin,
                       margin_place=a.margin_place,
                       pairs_train=int((~pairs[2]).sum()), pairs_test=int(pairs[2].sum()),
                       agreement_before=agree_before, agreement_after=agreement(),
                       agreement_our_cells=round(float(np.mean((ta[:, 3] > tb[:, 3]) + 0.5 * (ta[:, 3] == tb[:, 3]))), 4))
    print(json.dumps(summary))
    with open(HERE / "results" / "fits.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
