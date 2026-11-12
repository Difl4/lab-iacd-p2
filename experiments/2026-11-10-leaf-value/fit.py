"""Can a learned leaf value beat today's territory value? Fits the candidates on dataset.py's training games and
scores them on its held-out games (game id % 10 == 0, never trained on).

    python fit.py DATA.npz OUT.json [--epochs 8]

Candidates, each on the search's value scale:
  territory        nb_leaf_value as the search uses it today
  calibrated       a * territory + b, fitted (the floor every other candidate must beat; record 0009)
  linear           a sigmoid of a weighted sum of the territory pass's numbers (dataset.FEATURES): the blend, tuned
  numbers MLP      an MLP on the same numbers
  correction, ...  calibrated + an MLP correction from the numbers and the 15x15 window, the whole board in blocks
                   (dataset.BOARD), or both; the last layer starts at zero, so each starts exactly at calibrated.
                   The inputs are cut at three points to show what each group adds: basic numbers (before
                   "frontier"), + our plugs (before "opp_plug_kept_min"), + the opponents' (before "mine_d10"),
                   + the recent past (all). With dataset.py's "source", scores also by kind of game.

Scores: squared error against the final place, overall and by turn; pair order (of two riders at one position with
different final places, how often the higher value is the one that finishes ahead); the same on the mistake
finder's slice: riders in the 30 turns before they were sealed into a small region and lost early. Differences
against calibrated carry a 95% interval from resampling test games.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PHASES = ((0, 50), (50, 150), (150, 300), (300, 10 ** 6))
MISTAKES = HERE.parent / "2026-11-08-mistake-finder" / "results"


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Correction(nn.Module):
    def __init__(self, n_features, window, hidden=(256, 128)):
        super().__init__()
        layers, width = [], n_features + window
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, base):
        return (base + self.out(self.body(x)).squeeze(-1)).clamp(0, 1)


class Numbers(nn.Module):
    def __init__(self, n_features, hidden=(64, 64)):
        super().__init__()
        layers, width = [], n_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x, base):
        return torch.sigmoid(self.net(x).squeeze(-1))


class Linear(Numbers):
    def __init__(self, n_features):
        super().__init__(n_features, hidden=())


def train(model, x, rows, base, y, epochs, batch=4096, lr=1e-3, seed=0):
    """`x(idx)`: the inputs of samples idx, built per batch (the whole set as float would not fit in memory)."""
    torch.manual_seed(seed)
    dev = device()
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(rows), max(1, len(rows) // batch)):
            opt.zero_grad()
            p = model(x(idx), base[idx].to(dev))
            loss = ((p - y[idx].to(dev)) ** 2).mean()
            loss.backward()
            opt.step()
    return model


def predict(model, x, rows, base, batch=65536):
    dev = device()
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(x(idx), base[idx].to(dev)).cpu().numpy()
                               for idx in np.array_split(rows, max(1, len(rows) // batch))])


def pair_order(pred, y, pos):
    """Per position: (pairs ordered right, pairs with different targets)."""
    right = np.zeros(pos.max() + 1)
    total = np.zeros(pos.max() + 1)
    order = np.argsort(pos, kind="stable")
    bounds = np.flatnonzero(np.diff(pos[order])) + 1
    for grp in np.split(order, bounds):
        if len(grp) < 2:
            continue
        dy = np.sign(y[grp][:, None] - y[grp][None, :])
        dp = np.sign(pred[grp][:, None] - pred[grp][None, :])
        mask = np.triu(dy != 0, 1)
        right[pos[grp[0]]] = ((dy == dp) & mask).sum() + 0.5 * ((dp == 0) & mask).sum()
        total[pos[grp[0]]] = mask.sum()
    return right, total


def mistake_slice(seed, rider, turn):
    """Samples of riders in the 30 turns before a seal that lost them the game early (mistake finder, gens 1-2)."""
    want = {}
    for f in ("mistake_loop_gen1.jsonl.gz", "mistake_loop_gen2.jsonl.gz"):
        path = MISTAKES / f
        if not path.exists():
            continue
        for line in gzip.open(path, "rt"):
            e = json.loads(line)
            if e["lost_early"]:
                want[(e["seed"], e["rider"])] = e["seal"]
    seal = np.array([want.get((int(s), int(r)), -1) for s, r in zip(seed, rider)])
    return (seal > 0) & (turn < seal) & (turn >= seal - 30) & (seed >= 1000000) & (seed < 3000000)


def scores(preds, y, game, turn, pos, slice_, resamples=1000, seed=0):
    """Per candidate: error and pair order overall, by phase and on the slice; and against calibrated, the
    difference with a 95% interval over resampled test games."""
    games, gi = np.unique(game, return_inverse=True)
    n_games = len(games)
    rng = np.random.default_rng(seed)
    boots = [np.bincount(rng.integers(0, n_games, n_games), minlength=n_games) for _ in range(resamples)]
    pos_game = np.zeros(pos.max() + 1, int)
    pos_game[pos] = gi

    def per_game(values, index, weights=None):
        w = np.ones_like(values) if weights is None else weights
        return np.bincount(index, values * w, n_games), np.bincount(index, w, n_games)

    out = {}
    base = preds["calibrated"]
    for name, p in preds.items():
        err = (p - y) ** 2
        row = {"mse": float(err.mean())}
        for lo, hi in PHASES:
            m = (turn >= lo) & (turn < hi)
            row[f"mse_{lo}_{hi}"] = float(err[m].mean())
        right, total = pair_order(p, y, pos)
        row["pair_order"] = float(right.sum() / total.sum())
        if slice_.any():
            row["slice_mse"] = float(err[slice_].mean())
            row["slice_overrating"] = float((p - y)[slice_].mean())   # > 0: thinks the doomed rider does better
        d = err - (base - y) ** 2
        num, den = per_game(d, gi)
        rn, rt = np.bincount(pos_game, right, n_games), np.bincount(pos_game, total, n_games)
        bright, _ = pair_order(base, y, pos)
        bn = np.bincount(pos_game, bright, n_games)
        diffs, pdiffs = [], []
        for b in boots:
            diffs.append((num * b).sum() / (den * b).sum())
            pdiffs.append(((rn - bn) * b).sum() / (rt * b).sum())
        row["mse_minus_calibrated"] = [float(d.mean()), *map(float, np.percentile(diffs, [2.5, 97.5]))]
        row["pair_order_minus_calibrated"] = [float((rn - bn).sum() / rt.sum()), *map(float, np.percentile(pdiffs, [2.5, 97.5]))]
        out[name] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    d = np.load(a.data)
    names = list(d["names"])
    f, y, test = d["features"], d["target"], d["test"]
    if not test.any():                       # a smoke test's few games: hold out the last one
        test = d["game"] == d["game"][-1]
    tr, te = ~test, test
    lv = f[:, names.index("leaf_value")]
    a_, b_ = np.polyfit(lv[tr], y[tr], 1)
    cal = np.clip(a_ * lv + b_, 0, 1).astype(np.float32)
    mu, sd = f[tr].mean(0), f[tr].std(0) + 1e-6
    dev = device()
    fx = torch.as_tensor((f - mu) / sd)
    maps = "window" in d.files                         # dataset.py --no-maps leaves the window and blocks out
    wx = torch.as_tensor(d["window"].reshape(len(y), -1)) if maps else None     # uint8, 0/1
    bx = torch.as_tensor(d["board"].reshape(len(y), -1)) if maps else None      # uint8, cells per block
    block = (128 // d["board"].shape[-1]) ** 2 if maps else 1

    basic = names.index("frontier")                    # the numbers before option 3's full-resolution facts
    ours = names.index("opp_plug_kept_min")            # ... before the opponents' plug facts
    known = names.index("mine_d10")                    # ... before the recent past

    def inputs(cols, *parts):
        def x(idx):
            idx = torch.as_tensor(idx)
            out = [fx[idx][:, :cols]]
            if "window" in parts:
                out.append(wx[idx].float())
            if "board" in parts:
                out.append(bx[idx].float() / block)
            return torch.cat(out, 1).to(dev)
        return x

    base = torch.as_tensor(cal)
    yt = torch.as_tensor(y)
    trn, ten = np.flatnonzero(tr), np.flatnonzero(te)
    preds = {"territory": lv[te], "calibrated": cal[te]}
    nf = len(names)
    models = {"correction, basic numbers": (Correction(basic, 0), inputs(basic)),
              "correction, basic + our plugs": (Correction(ours, 0), inputs(ours)),
              "correction, numbers, no history": (Correction(known, 0), inputs(known)),
              "correction, numbers only": (Correction(nf, 0), inputs(nf))}
    if maps:
        nw, nb = wx.shape[1], bx.shape[1]
        models = {"linear": (Linear(nf), inputs(nf)), "numbers MLP": (Numbers(nf), inputs(nf)), **models,
                  "correction, window, basic numbers": (Correction(basic, nw), inputs(basic, "window")),
                  "correction, window": (Correction(nf, nw), inputs(nf, "window")),
                  "correction, board": (Correction(nf, nb), inputs(nf, "board")),
                  "correction, board + window": (Correction(nf, nb + nw), inputs(nf, "board", "window"))}
    for name, (model, x) in models.items():
        train(model, x, trn, base, yt, a.epochs)
        preds[name] = predict(model, x, ten, base)
        print(f"fitted {name}", flush=True)
    game, turn = d["game"][te], d["turn"][te]
    _, pos = np.unique(np.char.add(game, np.char.add("/", turn.astype(str))), return_inverse=True)
    slice_ = mistake_slice(d["seed"][te], d["rider"][te], turn)
    res = {"samples_train": int(tr.sum()), "samples_test": int(te.sum()), "games_test": int(len(np.unique(game))),
           "slice_samples": int(slice_.sum()), "calibration": [float(a_), float(b_)], "epochs": a.epochs,
           "scores": scores(preds, y[te], game, turn, pos, slice_)}
    if "source" in d.files:                            # by kind of game: self-play vs riders of mixed strength
        src = d["source"][te]
        mixed = np.char.startswith(src.astype(str), "gen3-recipe/")          # arms' weak riders, paired runs' greedy
        res["by_kind"] = {}
        for kind, m in (("self-play", ~mixed), ("mixed strength", mixed)):
            if not m.any():
                continue
            _, pk = np.unique(np.char.add(game[m], np.char.add("/", turn[m].astype(str))), return_inverse=True)
            res["by_kind"][kind] = {"samples": int(m.sum()), "games": int(len(np.unique(game[m]))),
                                    "scores": scores({k: v[m] for k, v in preds.items()}, y[te][m], game[m], turn[m],
                                                     pk, slice_[m])}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name, row in res["scores"].items():
        lo = row["mse_minus_calibrated"]
        print(f"{name:38s} mse {row['mse']:.4f}  vs calibrated {lo[0]:+.4f} [{lo[1]:+.4f}; {lo[2]:+.4f}]  "
              f"pair order {row['pair_order']:.3f}  by phase " +
              " ".join(f"{row[f'mse_{l}_{h}']:.3f}" for l, h in PHASES))
    for kind, part in res.get("by_kind", {}).items():
        print(f"-- {kind}: {part['games']} games")
        for name, row in part["scores"].items():
            lo = row["mse_minus_calibrated"]
            print(f"   {name:35s} mse {row['mse']:.4f}  vs calibrated {lo[0]:+.4f} [{lo[1]:+.4f}; {lo[2]:+.4f}]")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
