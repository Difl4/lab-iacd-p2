"""Why are the learned values too optimistic about riders about to be sealed in, and does a variant fix it?

    python collapse.py DATA.npz OUT.json [--epochs 8]

DATA: dataset.py's output (facts). Inputs: the basic numbers + our plug facts (the cheapest candidate that keeps the
gain). Variants of the correction: on calibrated territory (as fit.py), on raw territory, each also trained with
weight 1 + LOW_WEIGHT * (1 - target) (low places count more). Scored on the held-out games: overall error and pair
order, and on two slices: "dies soon" = the samples of a rider in the 30 turns before its last sample, when it does
not live to the game's last sample (impartial: from the replay alone), and fit.py's mistake-finder slice. Per slice:
the mean value minus the mean final place (> 0 = too optimistic) and the error.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit import Correction, device, mistake_slice, pair_order, predict

LOW_WEIGHT = 4.0
SOON = 30


def train_weighted(model, x, rows, base, y, w, epochs, batch=4096, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    dev = device()
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(rows), max(1, len(rows) // batch)):
            opt.zero_grad()
            p = model(x(idx), base[idx].to(dev))
            loss = (w[idx].to(dev) * (p - y[idx].to(dev)) ** 2).mean()
            loss.backward()
            opt.step()
    return model


def dies_soon(game, rider, turn):
    """Samples within SOON turns before the rider's last sample, for riders whose last sample is before the game's."""
    key = np.char.add(game, np.char.add("/", rider.astype(str)))
    last_rider = {}
    for k, t in zip(key, turn):
        last_rider[k] = max(last_rider.get(k, -1), t)
    last_game = {}
    for g, t in zip(game, turn):
        last_game[g] = max(last_game.get(g, -1), t)
    lr = np.array([last_rider[k] for k in key])
    lg = np.array([last_game[g] for g in game])
    return (lr < lg) & (turn >= lr - SOON)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    d = np.load(a.data)
    names = list(d["names"])
    f, y, test = d["features"], d["target"], d["test"]
    if not test.any():
        test = d["game"] == d["game"][-1]
    tr, te = ~test, test
    lv = f[:, names.index("leaf_value")].astype(np.float32)
    a_, b_ = np.polyfit(lv[tr], y[tr], 1)
    cal = np.clip(a_ * lv + b_, 0, 1).astype(np.float32)
    cols = names.index("opp_plug_kept_min")                     # basic numbers + our plug facts
    mu, sd = f[tr, :cols].mean(0), f[tr, :cols].std(0) + 1e-6
    fx = torch.as_tensor((f[:, :cols] - mu) / sd)
    dev = device()
    x = lambda idx: fx[torch.as_tensor(idx)].to(dev)                                # noqa: E731
    yt = torch.as_tensor(y)
    flat = torch.ones(len(y))
    low = torch.as_tensor(1 + LOW_WEIGHT * (1 - y))
    trn, ten = np.flatnonzero(tr), np.flatnonzero(te)
    preds = {"territory": lv[te], "calibrated": cal[te]}
    for name, base, w in (("on calibrated", cal, flat), ("on raw territory", lv, flat),
                          ("on calibrated, low weighted", cal, low), ("on raw territory, low weighted", lv, low)):
        model = train_weighted(Correction(cols, 0), x, trn, torch.as_tensor(base), yt, w, a.epochs)
        preds[name] = predict(model, x, ten, torch.as_tensor(base))
        print(f"fitted {name}", flush=True)
    game, turn, rider = d["game"][te], d["turn"][te], d["rider"][te]
    _, pos = np.unique(np.char.add(game, np.char.add("/", turn.astype(str))), return_inverse=True)
    slices = {"dies soon": dies_soon(game, rider, turn), "mistake finder": mistake_slice(d["seed"][te], rider, turn)}
    yte = y[te]
    out = {"samples_test": int(te.sum()), "slices": {k: int(v.sum()) for k, v in slices.items()}, "rows": {}}
    for name, p in preds.items():
        right, total = pair_order(p, yte, pos)
        row = {"mse": float(((p - yte) ** 2).mean()), "pair_order": float(right.sum() / total.sum())}
        for k, m in slices.items():
            row[k] = {"optimism": float((p - yte)[m].mean()), "mse": float(((p - yte) ** 2)[m].mean()),
                      "mean_value": float(p[m].mean()), "mean_place": float(yte[m].mean())}
        out["rows"][name] = row
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"test samples {out['samples_test']}; slices " + ", ".join(f"{k} {v}" for k, v in out["slices"].items()))
    for name, row in out["rows"].items():
        print(f"{name:32s} mse {row['mse']:.4f} pair {row['pair_order']:.3f}  " +
              "  ".join(f"{k}: optimism {row[k]['optimism']:+.3f} mse {row[k]['mse']:.4f}" for k in slices))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
