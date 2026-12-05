"""Train the opponent model on opp_data.py's rows: which of its three moves a rider plays, from its window and the
table's three facts. A NumPy MLP (678-128-64-3, ReLU), softmax over the moves that do not crash, cross-entropy, Adam.

    python opp_fit.py results/opp_d1.npz --out results/nets/opp1.npz [--epochs 10]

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
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = np.load(HERE / a.data)
    facts = d["facts"].astype(np.float32)
    free, move, test = d["free"], d["move"].astype(np.int64), d["test"]
    win = d["window"]
    mu = np.concatenate((np.zeros(win.shape[1]), facts[~test].mean(0))).astype(np.float32)
    sd = np.concatenate((np.ones(win.shape[1]), facts[~test].std(0) + 1e-6)).astype(np.float32)

    def X(rows):
        return (np.hstack((win[rows].astype(np.float32), facts[rows])) - mu) / sd

    rng = np.random.default_rng(a.seed)
    sizes = (X(np.arange(1)).shape[1], 128, 64, 3)
    params = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        params += [(rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32), np.zeros(o, np.float32)]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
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
    np.savez(HERE / a.out, mu=mu, sd=sd, **{k: v for k, v in zip(("w1", "b1", "w2", "b2", "w3", "b3"), params)})
    first = np.zeros((len(te), 3))
    first[np.arange(len(te)), np.where(free[te, 0], 0, np.where(free[te, 1], 1, 2))] = 1
    first = 0.98 * first + 0.02 * free[te] / np.maximum(free[te].sum(1, keepdims=True), 1)
    rows = [report(first, move[te], free[te], "first safe move"),
            report(d["table"][te] + 1e-9 * free[te], move[te], free[te], "table"),
            report(pt, move[te], free[te], "net")]
    for r in rows:
        print(r)
    with open(HERE / "results" / "opp.jsonl", "a") as fh:
        fh.write(json.dumps({"data": a.data, "out": a.out, "epochs": a.epochs, "train": int(len(tr)),
                             "test": int(len(te)), "compare": rows}) + "\n")


if __name__ == "__main__":
    main()
