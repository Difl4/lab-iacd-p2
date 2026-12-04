"""Fit the move model (features.probabilities: P(move) ~ exp(w . facts)) on the earlier staff days and score it
against the search's straight table on the later ones: mean log-likelihood of the move made (nats; higher is
better), top-1 accuracy and the share of turns whose side it gets right, with 95% intervals over games.
    python fit.py decisions.npz [--split 2026-11-14] [--out model.json]"""
import argparse
import json
from pathlib import Path

import numpy as np

from features import NAMES, RAY

TABLE = Path(__file__).resolve().parents[2] / "agents" / "mcts" / "weights" / "straight_staff_open.json"


def table_probs(X, legal, prev):
    t = np.zeros((2, 2, 5))
    for key, p in json.loads(TABLE.read_text())["table"].items():
        a, b, c = (int(x) for x in key.split(","))
        t[a, b - 2, c - 1] = p
    k = legal.sum(1)
    d = np.where(legal[:, 0], 1 + np.rint(X[:, 0, 2] * RAY), 0)
    bucket = np.select([d <= 1, d == 2, d <= 4, d <= 8], [0, 1, 2, 3], 4)
    ps = t[prev, np.clip(k - 2, 0, 1), bucket]
    P = legal / k[:, None]
    straight = legal[:, 0] & (k > 1)
    P[straight] = 0
    P[straight, 0] = ps[straight]
    turns = legal[:, 1:].sum(1)
    for m in (1, 2):
        P[straight, m] = np.where(legal[straight, m], (1 - ps[straight]) / np.maximum(turns[straight], 1), 0)
    return P


def model_probs(w, X, legal):
    s = np.where(legal, X @ w, -np.inf)
    s -= s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def fit(X, legal, move, l2=1e-3):
    import torch
    x, m = torch.as_tensor(X), torch.as_tensor(move)
    mask = torch.as_tensor(legal)
    w = torch.zeros(X.shape[2], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = (x @ w).masked_fill(~mask, float("-inf"))
        loss = torch.nn.functional.cross_entropy(s, m) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()


def scores(P, move, legal, game):
    idx = np.arange(len(move))
    ll = np.log(np.maximum(P[idx, move], 1e-12))
    top = P.argmax(1) == move
    turned = (move != 0) & legal[:, 1] & legal[:, 2]                     # a turn with both sides free
    side_tie = turned & np.isclose(P[:, 1], P[:, 2])
    side = turned & ~side_tie & ((P[:, 1] > P[:, 2]) == (move == 1))
    gs = np.unique(game)
    rng = np.random.default_rng(0)
    by = [np.flatnonzero(game == g) for g in gs]
    bs = [ll[np.concatenate([by[j] for j in rng.integers(0, len(gs), len(gs))])].mean() for _ in range(300)]
    side_rate = (side.sum() + 0.5 * side_tie.sum()) / max(turned.sum(), 1)
    return ll.mean(), np.percentile(bs, [2.5, 97.5]), top.mean(), side_rate, turned.sum(), ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions")
    ap.add_argument("--split", default="2026-11-14")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = np.load(a.decisions)
    X, legal, move, prev, game = d["X"].astype(np.float64), d["legal"], d["move"].astype(int), d["prev"].astype(int), d["game"]
    train = game < a.split
    test = ~train
    print(f"train {train.sum()} decisions ({len(np.unique(game[train]))} games), test {test.sum()} ({len(np.unique(game[test]))} games)")
    w = fit(X[train], legal[train], move[train])
    print("weights:", ", ".join(f"{n} {v:+.2f}" for n, v in zip(NAMES, w)))
    out = {}
    for label, P in (("table (search now)", table_probs(X[test], legal[test], prev[test])),
                     ("model", model_probs(w, X[test], legal[test]))):
        ll, ci, top, side, nt, per = scores(P, move[test], legal[test], game[test])
        out[label] = per
        print(f"{label:20s} log-lik {ll:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  top-1 {top:.3f}  turn side right {side:.3f} of {nt} turns")
    diff = out["model"] - out["table (search now)"]
    gs = np.unique(game[test])
    by = [np.flatnonzero(game[test] == g) for g in gs]
    rng = np.random.default_rng(1)
    bs = [diff[np.concatenate([by[j] for j in rng.integers(0, len(gs), len(gs))])].mean() for _ in range(500)]
    print(f"model - table: {diff.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] nats a decision")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(names=NAMES, w=w.tolist(), trained_before=a.split, decisions=int(train.sum())), indent=1))


if __name__ == "__main__":
    main()
