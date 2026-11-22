"""The root prior's strength k tuned offline (20 Nov, Tiago): on reference set v2 (600 positions of our games, each
move's value from two 51,200-iteration searches; ../2026-11-13-foveated-mlp/score_v2.py), main's search with the root priors
fovea_root.blend(net1, MLP, k) at a tournament-sized budget (TREES trees x ITERS iterations: 8 cores, 1 s), the same
seeds for every k (paired); a pick PASSES unless the reference shows it clearly worse (score_v2.judge, z = 2).
Reported per k: pass rate and regret, all and by phase, with each k's difference to k = 0 (main) over positions.

    python tune_k.py OUT.npz --half A --ks 0 0.5 1 2 [--iters 4800 --trees 8 --seeds 2 --limit N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent / "2026-11-13-foveated-mlp"      # the reference set and its scoring
sys.path[:0] = [str(H), str(H / "fovea")]

import score_v2 as V  # noqa: E402
from agents.mcts import fovea_root  # noqa: E402
from agents.mcts import play as P  # noqa: E402
from agents.mcts.optimized import nb_net_input, nb_net_policy  # noqa: E402

PHASES = ((0, 100), (100, 300), (300, 10 ** 6))


def prevs(half):
    """Each position's riders' previous moves (as the reference searched them), in V.positions' order."""
    import glob
    files = sorted(f for f in glob.glob(str(H / "refset" / "*.npz")) if not f.endswith(".tmp.npz"))
    files = files[0 if half == "A" else 1::2] if half in ("A", "B") else files
    return np.concatenate([np.load(f)["prev"] for f in files])


def as_ours(p, prev, j):
    """Position j with its rider first (the search plays rider 0)."""
    i = int(p["rider"][j])
    order = [i] + [k for k in range(len(p["alive"][j])) if k != i]
    return (p["board"][j].astype(np.uint8), p["heads"][j][order].astype(np.int32),
            p["heading"][j][order].astype(np.int8), p["alive"][j][order].astype(np.bool_),
            prev[j][order].astype(np.int32))


def pick(b, heads, heading, alive, prev, k, seed, a, with_net, mlp):
    forest = P.new_forest(a.trees, P.CAPACITY, seed)
    x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
    p_net = nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))
    forest[5][:, 0, :] = fovea_root.blend(p_net, fovea_root.policy(mlp, x), k)
    table = P.straight("MCTS_NET")
    P._search(forest, b, heads, heading, alive, a.iters, with_net, None, table, prev if table is not None else None,
              options=P.knobs(P.seat_of("MCTS_NET")))
    return int(P.best_move(forest))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--half", default="A")
    ap.add_argument("--ks", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3])
    ap.add_argument("--iters", type=int, default=4800)
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    p = V.positions(a.half)
    prev = prevs(a.half)
    assert len(prev) == len(p["turn"])
    n = a.limit or len(p["turn"])
    with_net = P.net("MCTS_NET")
    mlp = fovea_root.load(str(Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    picks = np.zeros((n, len(a.ks), a.seeds), np.int64)
    t0 = time.time()
    for j in range(n):
        pos = as_ours(p, prev, j)
        for s in range(a.seeds):
            for c, k in enumerate(a.ks):
                picks[j, c, s] = pick(*pos, k, 1_000_003 * s + 7919 * j + 17, a, with_net, mlp)
        if j % 25 == 0:
            print(f"{j + 1}/{n} positions, {time.time() - t0:.0f} s", flush=True)
    sub = {key: (v[:n] if hasattr(v, "__len__") and len(v) == len(p["turn"]) else v) for key, v in p.items()}
    turn = sub["turn"]
    ok = np.zeros(picks.shape, bool); reg = np.zeros(picks.shape)
    for c in range(len(a.ks)):
        for s in range(a.seeds):
            ok[:, c, s], reg[:, c, s] = V.judge(sub, picks[:, c, s], 2)
    okm, regm = ok.mean(2), reg.mean(2)                                   # per position, over seeds
    print(f"half {a.half}, {n} positions, {a.trees} trees x {a.iters} iterations, {a.seeds} seeds; "
          f"pass (z=2) and regret; difference to k=0 with 95% interval over positions")
    for c, k in enumerate(a.ks):
        line = f"k {k:4.2f}: pass {okm[:, c].mean():.3f} regret {regm[:, c].mean():.4f}"
        d = okm[:, c] - okm[:, 0]
        line += f" | pass vs k0 {d.mean():+.3f} [{d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(n):+.3f}, " \
                f"{d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(n):+.3f}]"
        for lo, hi in PHASES:
            m = (turn >= lo) & (turn < hi)
            line += f" | t{lo}-{hi if hi < 10 ** 6 else ''}: {okm[m, c].mean():.3f} (n {m.sum()})"
        print(line)
    np.savez(a.out, picks=picks, ks=np.array(a.ks), ok=ok, regret=reg, turn=turn, set=sub["set"])


if __name__ == "__main__":
    main()
