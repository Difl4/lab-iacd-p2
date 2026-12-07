"""Train a window net (the BASIC numbers + the rider's 15x15 window) for mm_brs_value's leaf: fit.py's net and losses,
with add_windows.py's files.

    python fit_window.py results/data_d1_w.npz --pairs results/pairs_d2_w.npz --from results/nets/rl1.npz \
        --out results/nets/w1.npz [--epochs 20] [--pair-weight 1] [--pair-scale 100] [--margin 8]

Inputs: the 12 numbers standardised as in --from's net, then the window's 675 cells as they are (0/1: mean 0, sd 1, so
the search's first layer only adds the set cells). The net starts as --from (a 12-input net) with zero weights from
every window cell, so before training it is exactly that net; training adds what the window shows. Losses as
fit.py: squared error on the final place (data) + the RankNet comparison loss on sibling children (pairs, from their
teacher's values; margin in cells for territory's teacher, --margin-place for a net's). Held-out games (seed % 10 ==
0) are never trained on.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from agents.mcts.value import load_value, value_forward  # noqa: E402
from fit import WIN, Net, held_out  # noqa: E402


def load_data(paths):
    ds = [np.load(p) for p in paths]
    cat = lambda k: np.concatenate([d[k] for d in ds])      # noqa: E731
    return cat("features").astype(np.float32), cat("window"), cat("target"), cat("test"), cat("seed")


def load_pairs(paths, margin, margin_place):
    """Per pairs file: features (P, 3, 12), windows (P, 3, 675), and the list (row, better, worse, held-out)."""
    F, W, idx = [], [], []
    base = 0
    for p in paths:
        d = np.load(p)
        v, ok, test = d["values"], d["valid"], d["test"]
        m = margin_place if "scale" in d.files and str(d["scale"]) == "place" else margin
        lost, won = v <= -WIN / 2, v >= WIN / 2
        for i, j in ((0, 1), (0, 2), (1, 2)):
            both = ok[:, i] & ok[:, j] & ~(lost[:, i] & lost[:, j]) & ~(won[:, i] & won[:, j])
            for hi, lo in ((i, j), (j, i)):
                rows = np.flatnonzero(both & (v[:, hi] - v[:, lo] >= m))
                idx.append(np.stack([rows + base, np.full(len(rows), hi), np.full(len(rows), lo), test[rows]], 1))
        F.append(d["features"].astype(np.float32))
        W.append(d["windows"])
        base += len(v)
    return np.concatenate(F), np.concatenate(W), np.concatenate(idx)


def widen(net, extra):
    """`net` with `extra` more inputs, unstandardised and with zero weights: the same function of the first ones."""
    w1, b1 = net.layers[0]
    net.mu = np.concatenate((net.mu, np.zeros(extra)))
    net.sd = np.concatenate((net.sd, np.ones(extra)))
    net.layers[0] = (np.vstack((w1, np.zeros((extra, w1.shape[1]), np.float32))), b1)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="+")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--from", dest="source", required=True,
                    help="the weights file to start from: a 12-input net (widened) or a window net")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--pair-scale", type=float, default=100.0)
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--margin-place", type=float, default=0.005)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    f, w, final, test, seeds = load_data(a.data)
    extra = w.shape[1]
    net = Net.load(a.source)
    if net.mu.shape[0] != f.shape[1] + extra:          # a 12-input net: widen it; a window net goes on as it is
        net = widen(net, extra)
    PF, PW, pidx = load_pairs(a.pairs, a.margin, a.margin_place) if a.pairs else (None, None, np.zeros((0, 4), int))
    ptr, pte = pidx[pidx[:, 3] == 0], pidx[pidx[:, 3] == 1]

    def X(rows):
        return np.hstack((f[rows], w[rows].astype(np.float32)))

    def child(p):
        return np.hstack((PF[p[:, 0], p[:, 1]], PW[p[:, 0], p[:, 1]].astype(np.float32))), \
            np.hstack((PF[p[:, 0], p[:, 2]], PW[p[:, 0], p[:, 2]].astype(np.float32)))

    te = np.flatnonzero(test)

    def predict(rows_or_x):
        return net.predict(rows_or_x)

    def agreement(p):
        if len(p) == 0:
            return None
        A, B = child(p)
        pa, pb = predict(A), predict(B)
        return round(float(np.mean((pa > pb) + 0.5 * (pa == pb))), 4)

    def cells(p):
        a_, b_ = PF[p[:, 0], p[:, 1], 3], PF[p[:, 0], p[:, 2], 3]
        return round(float(np.mean((a_ > b_) + 0.5 * (a_ == b_))), 4) if len(p) else None

    calib = np.clip(np.polyval(np.polyfit(f[~test, 0], final[~test], 1), f[:, 0]), 0, 1)
    before = predict(X(te))
    agree_before = agreement(pte)
    rng = np.random.default_rng(a.seed)
    params = [p for wb in net.layers for p in wb]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    t = 0
    tr = np.flatnonzero(~test)
    batch = 4096
    for epoch in range(a.epochs):
        for idx in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
            t += 1
            gs = [g for gw in net.grads(X(idx), final[idx]) for g in gw]
            if len(ptr):
                A, B = child(ptr[rng.integers(0, len(ptr), batch)])
                p_, cache = net.forward(np.concatenate((A, B)))
                z = a.pair_scale * (p_[:batch] - p_[batch:])
                s = 1 / (1 + np.exp(np.clip(z, -50, 50)))
                dp = np.concatenate((-a.pair_scale * s, a.pair_scale * s)) / batch
                gs = [g + a.pair_weight * h for g, h in zip(gs, [g for gw in net.backward(cache, dp) for g in gw])]
            for p, g, mk, vk in zip(params, gs, m1, m2):
                mk *= 0.9
                mk += 0.1 * g
                vk *= 0.999
                vk += 0.001 * g * g
                p -= a.lr * (mk / (1 - 0.9 ** t)) / (np.sqrt(vk / (1 - 0.999 ** t)) + 1e-8)
        if epoch % 5 == 4 or epoch == a.epochs - 1:
            e = held_out(predict(X(te)), final[te], seeds[te])["error"]
            print(f"  epoch {epoch + 1}: held-out error {e}, pair agreement {agreement(pte)}", flush=True)
    net.save(a.out)
    pred = predict(X(te))
    wts = load_value(a.out)
    rows = te[:: max(1, len(te) // 500)]
    ours = np.array([value_forward(wts, X(np.array([i]))[0].astype(np.float64)) for i in rows])
    check = float(np.abs(ours - predict(X(rows))).max())
    summary = {"data": a.data, "pairs": a.pairs, "from": a.source, "out": a.out, "epochs": a.epochs,
               "pair_weight": a.pair_weight, "pair_scale": a.pair_scale, "margin": a.margin,
               "margin_place": a.margin_place, "train": int(len(tr)), "test": int(len(te)),
               "pairs_train": int(len(ptr)), "pairs_test": int(len(pte)),
               "calibrated": held_out(calib[te], final[te], seeds[te]),
               "before": held_out(before, final[te], seeds[te], calib[te]),
               "after": held_out(pred, final[te], seeds[te], calib[te]),
               "agreement_before": agree_before, "agreement_after": agreement(pte), "agreement_our_cells": cells(pte),
               "search_forward_max_difference": check}
    print(json.dumps(summary))
    with open(HERE / "results" / "fits.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
