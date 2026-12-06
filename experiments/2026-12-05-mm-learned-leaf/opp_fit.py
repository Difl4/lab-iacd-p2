"""Train the opponent model on opp_data.py's rows: which of its three moves a rider plays, from its window and the
table's three facts. A NumPy MLP (678-128-64-3, ReLU), softmax over the moves that do not crash, cross-entropy, Adam.

    python opp_fit.py results/opp_d1.npz --out results/nets/opp1.npz [--epochs 10]
    python opp_fit.py results/opp_d1.npz results/opp_staff.npz --no-prev --out results/nets/opp_mix.npz
    python opp_fit.py results/opp_staff.npz --no-prev --eval ../../agents/mm_brs_opp/weights/opp1.npz

Several data files (opp_data.py or opp_data_more.py): trained on all their training rows, reported on each file's
test rows apart. --no-prev drops the previous-move fact (agents/mm_brs_opp's 677 inputs). --eval NET reports a
trained net on the test rows without training.

Compared on the held-out games (seed % 10 == 0), on rows with a choice (two or more free moves), with the first safe
move (what mm_brs_fast's non-branching opponents play) and the table (agents/mm_table/opponents.py, the move
mm_brs_table predicts): accuracy, accuracy when the rider turns, and log-loss. Appended to results/opp.jsonl.
Weights: mu, sd (inputs), w1, b1, w2, b2, w3, b3.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h2 @ w3 + b3, (x, h1, h2)


def probs(logits, free):
    z = np.where(free, logits, -np.inf)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def report(p, move, free, name):
    ch = free.sum(1) >= 2
    p, move = p[ch], move[ch]
    pick = p.argmax(1)
    turn = move != 0
    ll = -np.log(np.clip(p[np.arange(len(move)), move], 1e-6, 1)).mean()
    return {"name": name, "accuracy": round(float((pick == move).mean()), 4),
            "accuracy_when_turning": round(float((pick == move)[turn].mean()), 4),
            "predicts_a_turn": round(float((pick != 0).mean()), 4), "log_loss": round(float(ll), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--also", nargs="*", default=[], help="data files only reported on, never trained on")
    ap.add_argument("--no-prev", action="store_true")
    ap.add_argument("--eval", help="report this net without training")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = a.data + [f for f in a.also if f not in a.data]
    ds = [np.load(HERE / f) for f in files]
    facts = np.concatenate([d["facts"] for d in ds]).astype(np.float32)
    if a.no_prev:
        facts = facts[:, 1:]
    free = np.concatenate([d["free"] for d in ds])
    move = np.concatenate([d["move"] for d in ds]).astype(np.int64)
    test = np.concatenate([d["test"] for d in ds])
    held = np.concatenate([np.full(len(d["move"]), k >= len(a.data)) for k, d in enumerate(ds)])
    table = np.concatenate([d["table"] for d in ds])
    part = np.concatenate([np.full(len(d["move"]), k) for k, d in enumerate(ds)])
    win = np.concatenate([d["window"] for d in ds])
    del ds
    mu = np.concatenate((np.zeros(win.shape[1]), facts[~test & ~held].mean(0))).astype(np.float32)
    sd = np.concatenate((np.ones(win.shape[1]), facts[~test & ~held].std(0) + 1e-6)).astype(np.float32)
    if a.eval:
        e = np.load(HERE / a.eval)
        mu, sd = e["mu"], e["sd"]
        params = [e[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")]
        a.epochs = 0

    def X(rows):
        return (np.hstack((win[rows].astype(np.float32), facts[rows])) - mu) / sd

    rng = np.random.default_rng(a.seed)
    sizes = (X(np.arange(1)).shape[1], 128, 64, 3)
    params = [] if not a.eval else params
    for i, o in zip(sizes[:-1], sizes[1:]) if not a.eval else ():
        params += [(rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32), np.zeros(o, np.float32)]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    tr, te = np.flatnonzero(~test & ~held), np.flatnonzero(test)
    t = 0
    for epoch in range(a.epochs):
        for idx in np.array_split(rng.permutation(tr), max(1, len(tr) // 4096)):
            t += 1
            x = X(idx)
            logits, (x, h1, h2) = forward(params, x)
            p = probs(logits, free[idx])
            g = p.copy()
            g[np.arange(len(idx)), move[idx]] -= 1
            g /= len(idx)
            w1, b1, w2, b2, w3, b3 = params
            gw3, gb3 = h2.T @ g, g.sum(0)
            d2 = (g @ w3.T) * (h2 > 0)
            gw2, gb2 = h1.T @ d2, d2.sum(0)
            d1 = (d2 @ w2.T) * (h1 > 0)
            gw1, gb1 = x.T @ d1, d1.sum(0)
            for k, (pp, gg) in enumerate(zip(params, (gw1, gb1, gw2, gb2, gw3, gb3))):
                m1[k] = 0.9 * m1[k] + 0.1 * gg
                m2[k] = 0.999 * m2[k] + 0.001 * gg * gg
                pp -= a.lr * (m1[k] / (1 - 0.9 ** t)) / (np.sqrt(m2[k] / (1 - 0.999 ** t)) + 1e-8)
        pt = np.concatenate([probs(forward(params, X(c))[0], free[c]) for c in np.array_split(te, 20)])
        print(f"epoch {epoch + 1}: {report(pt, move[te], free[te], 'net')}", flush=True)
    if a.out:
        np.savez(HERE / a.out, mu=mu, sd=sd, **{k: v for k, v in zip(("w1", "b1", "w2", "b2", "w3", "b3"), params)})
    pt = np.concatenate([probs(forward(params, X(c))[0], free[c]) for c in np.array_split(te, 20)])
    compare = {}
    for k, f in enumerate(files):
        sel = part[te] == k
        t, ft = te[sel], free[te[sel]]
        first = np.zeros((len(t), 3))
        first[np.arange(len(t)), np.where(ft[:, 0], 0, np.where(ft[:, 1], 1, 2))] = 1
        first = 0.98 * first + 0.02 * ft / np.maximum(ft.sum(1, keepdims=True), 1)
        compare[f] = [report(first, move[t], ft, "first safe move"),
                      report(table[t] + 1e-9 * ft, move[t], ft, "table"),
                      report(pt[sel], move[t], ft, "net")]
        print(f, len(t), "test rows")
        for r in compare[f]:
            print(" ", r)
    with open(HERE / "results" / "opp.jsonl", "a") as fh:
        fh.write(json.dumps({"data": a.data, "also": a.also, "out": a.out, "eval": a.eval, "no_prev": a.no_prev,
                             "epochs": a.epochs, "train": int(len(tr)), "test": int(len(te)),
                             "compare": compare}) + "\n")


if __name__ == "__main__":
    main()
