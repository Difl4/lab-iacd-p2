"""The learned root-prior strength (21 Nov, Tiago: a continuous k per move, not a grid search): k = K_MAX *
sigmoid(w . features(position, budget)), fitted to k_labels.py's searches. Per position and budget the search at each
grid k gives an expected regret (its root visit shares times each move's regret on reference set v2, score_v2.judge);
between grid points the regret is linear in k, so the objective is continuous in w. Fitted on half A, reported on
half B against the best constant k, both paired over positions (95% interval).

    python k_fit.py LABELS.npz [...] --out gate.npz
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

H = Path(__file__).resolve().parent.parent / "2026-11-13-foveated-mlp"      # the reference set and its scoring
sys.path[:0] = [str(H), str(H / "fovea"), str(Path(__file__).resolve().parent)]

import score_v2 as V  # noqa: E402
from gate import K_MAX, NAMES, features, k_of  # noqa: E402

def curve_at(curves, ks, k):
    """curves (n, len(ks)) read at k (n,), linear between grid points."""
    i = np.clip(np.searchsorted(ks, k) - 1, 0, len(ks) - 2)
    f = (k - ks[i]) / (ks[i + 1] - ks[i])
    rows = np.arange(len(k))
    return (1 - f) * curves[rows, i] + f * curves[rows, i + 1]


def load(paths):
    parts = [np.load(f) for f in paths]
    ks, budgets = parts[0]["ks"], parts[0]["budgets"]
    assert all(np.array_equal(d["ks"], ks) and np.array_equal(d["budgets"], budgets) for d in parts)
    cat = {key: np.concatenate([d[key] for d in parts]) for key in ("rows", "visits", "picks", "p_net", "p_mlp")}
    return cat, ks, budgets


def regret_per_move(p):
    """(n, 3): each move's regret on the reference (an unexplored move: the worst explored one's)."""
    return np.stack([V.judge(p, np.full(len(p["turn"]), a), 2)[1] for a in range(3)], 1)


def table(p, lab, ks, budgets):
    """Rows (position x budget): features, the soft regret curve over ks, the played (argmax) regret curve."""
    rows = lab["rows"]
    reg = regret_per_move(p)[rows]                                        # (n, 3)
    vis = lab["visits"].astype(float)                                     # (n, B, K, S, 3)
    share = vis / np.maximum(vis.sum(-1, keepdims=True), 1)
    soft = (share * reg[:, None, None, None, :]).sum(-1).mean(-1)         # (n, B, K)
    hard = np.take_along_axis(np.broadcast_to(reg[:, None, None, None, :], vis.shape), lab["picks"][..., None],
                              -1)[..., 0].mean(-1)
    xs, ss, hs, half, setv = [], [], [], [], []
    for u, iters in enumerate(budgets):
        xs.append(features(p["turn"][rows], p["alive_count"][rows], lab["p_net"], lab["p_mlp"],
                           np.full(len(rows), float(iters))))
        ss.append(soft[:, u]); hs.append(hard[:, u])
        half.append(p["game"][rows]); setv.append(p["set"][rows])
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(hs), np.concatenate(half), np.concatenate(setv)


def fit(x, curves, ks, l2, steps=3000):
    """Adam on the mean regret at k(x): linear in k between grid points, so its gradient exists almost everywhere."""
    xt, ct, kt = (torch.as_tensor(v, dtype=torch.float64) for v in (x, curves, ks))
    rows = torch.arange(len(xt))
    best = None
    for start in (-2.0, 0.0, 1.0):                                        # k 0.24, 1, 1.46 everywhere
        w = torch.zeros(x.shape[1], dtype=torch.float64); w[0] = start
        w.requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.05)
        for _ in range(steps):
            k = K_MAX * torch.sigmoid(xt @ w)
            i = (torch.searchsorted(kt, k.detach()) - 1).clamp(0, len(ks) - 2)
            f = (k - kt[i]) / (kt[i + 1] - kt[i])
            loss = ((1 - f) * ct[rows, i] + f * ct[rows, i + 1]).mean() + l2 * (w[1:] ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        if best is None or loss.item() < best[0]:
            best = (loss.item(), w.detach().numpy().copy())
    return best[1]


def paired(a, b):
    d = a - b
    h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--l2", type=float, default=1e-4)
    a = ap.parse_args()
    lab, ks, budgets = load(a.labels)
    p = V.positions("all")
    x, soft, hard, half, setv = table(p, lab, ks, budgets)
    game = half                                                           # file index: odd = half B
    inB = game % 2 == 1
    fold = (game // 2) % 2                                                # B's games alternate between folds
    print(f"{len(lab['rows'])} positions ({int(inB.sum() / len(budgets))} in half B) x {len(budgets)} budgets "
          f"{list(budgets)}; ks {list(ks)}")
    kb = np.zeros(len(x))
    learned = {n: np.zeros(len(x)) for n in ("soft", "played")}
    const = {n: np.zeros(len(x)) for n in ("soft", "played")}
    for f in (0, 1):
        fit_m, test_m = inB & (fold != f), inB & (fold == f)
        w_f = fit(x[fit_m], soft[fit_m], ks, a.l2)
        c = int(soft[fit_m].mean(0).argmin())                             # the fitting fold's best constant k
        kb[test_m] = k_of(w_f, x[test_m])
        for n, curves in (("soft", soft), ("played", hard)):
            learned[n][test_m] = curve_at(curves[test_m], ks, kb[test_m])
            const[n][test_m] = curves[test_m, c]
        print(f"fold {f}: fitted on {int(fit_m.sum())} rows, best constant k {ks[c]:g}; "
              + ", ".join(f"{n} {v:+.2f}" for n, v in zip(NAMES, w_f)))
    print("half B soft regret per constant k: " + ", ".join(f"{k:g} {v:.4f}" for k, v in zip(ks, soft[inB].mean(0))))
    print(f"held-out learned k: mean {kb[inB].mean():.2f}, 10/50/90% {np.percentile(kb[inB], [10, 50, 90]).round(2)}")
    for n in ("soft", "played"):
        for which in ("all", "hard", "random"):
            m = inB & ((setv == which) if which != "all" else True)
            print(f"held out {n:6s} {which:6s} (n {m.sum()}): learned {learned[n][m].mean():.4f}, "
                  f"fold's best constant {const[n][m].mean():.4f}, learned - constant {paired(learned[n][m], const[n][m])}")
        for u, iters in enumerate(budgets):
            m = inB & (x[:, -1] == np.log2(iters / 4800))
            print(f"  budget {iters}: learned k mean {kb[m].mean():.2f}, learned - constant "
                  f"{paired(learned[n][m], const[n][m])}")
    w = fit(x[inB], soft[inB], ks, a.l2)
    print("saved gate (all of B): " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(NAMES, w)))
    if a.out:
        np.savez(a.out, w=w, names=np.array(NAMES), k_max=K_MAX)


if __name__ == "__main__":
    main()
