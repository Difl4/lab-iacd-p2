"""Labels for the learned root-prior strength (20-21 Nov, Tiago: a k predicted per move, a continuous number). On
reference set v2 (600 positions of our games, each move's value from two 51,200-iteration searches;
../2026-11-13-foveated-mlp/score_v2.py) main's search with the root priors fovea_root.blend(net1, MLP, k) runs at each k of a
grid and each budget (iterations per tree), the same seeds for every k (paired), and the root's visits per move are
kept; k_fit.py turns them into regret curves over k and fits k(features). The budget is a grid axis because a bigger
search overrides a prior more easily (Tiago, 20 Nov), so the gate is given the budget as a feature.

    python k_labels.py OUT.npz [--ks ...] [--budgets 600 4800] [--trees 1] [--seeds 2] [--shard 0/8] [--limit N]

--half picks the positions (default B); --shard i/n takes every n-th from i, so n
processes on n cores cover the set.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent / "2026-11-13-foveated-mlp"      # the reference set and its scoring
sys.path[:0] = [str(H), str(H / "fovea"), str(Path(__file__).resolve().parent)]

import score_v2 as V  # noqa: E402
from tune_k import as_ours, prevs  # noqa: E402
from agents.mcts import fovea_root  # noqa: E402
from agents.mcts import play as P  # noqa: E402
from agents.mcts.optimized import nb_net_input, nb_net_policy  # noqa: E402

KS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def root_visits(forest):
    """(3,) visits per move at the root, summed over the trees (0 for an illegal move)."""
    child, visits = forest[0], forest[1]
    out = np.zeros(3, np.int64)
    for t in range(child.shape[0]):
        for a in range(3):
            c = child[t, 0, a]
            if c >= 0:
                out[a] += visits[t, c]
    return out


def priors(b, heads, heading, alive, with_net, mlp):
    x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
    return (nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1])),
            fovea_root.policy(mlp, x))


def search(pos, p_net, p_mlp, k, iters, trees, seed, with_net):
    b, heads, heading, alive, prev = pos
    forest = P.new_forest(trees, P.CAPACITY, seed)
    forest[5][:, 0, :] = fovea_root.blend(p_net, p_mlp, k)
    table = P.straight("MCTS_NET")
    P._search(forest, b, heads, heading, alive, iters, with_net, None, table, prev if table is not None else None,
              options=P.knobs(P.seat_of("MCTS_NET")))
    return root_visits(forest), int(P.best_move(forest))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ks", type=float, nargs="+", default=list(KS))
    ap.add_argument("--budgets", type=int, nargs="+", default=[600, 4800])
    ap.add_argument("--trees", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--half", default="B", help="A, B or all (k_fit.py fits on B: the MLP was chosen on A)")
    a = ap.parse_args()
    p, prev = V.positions("all"), prevs("all")
    assert len(prev) == len(p["turn"])
    i0, n_sh = map(int, a.shard.split("/"))
    rows = np.arange(len(p["turn"]))
    if a.half != "all":
        rows = rows[p["game"] % 2 == (0 if a.half == "A" else 1)]       # V.positions: half A = even files
    rows = rows[i0::n_sh]
    if a.limit:
        rows = rows[:a.limit]
    with_net = P.net("MCTS_NET")
    mlp = fovea_root.load(str(Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    shape = (len(rows), len(a.budgets), len(a.ks), a.seeds)
    visits, picks = np.zeros(shape + (3,), np.int64), np.zeros(shape, np.int64)
    p_nets, p_mlps, secs = np.zeros((len(rows), 3)), np.zeros((len(rows), 3)), np.zeros(shape)
    t0 = time.time()
    for r, j in enumerate(rows):
        pos = as_ours(p, prev, j)
        p_nets[r], p_mlps[r] = priors(*pos[:4], with_net, mlp)
        for u, iters in enumerate(a.budgets):
            for s in range(a.seeds):
                for c, k in enumerate(a.ks):
                    t = time.perf_counter()
                    visits[r, u, c, s], picks[r, u, c, s] = search(pos, p_nets[r], p_mlps[r], k, iters, a.trees,
                                                                   1_000_003 * s + 7919 * int(j) + 17, with_net)
                    secs[r, u, c, s] = time.perf_counter() - t
        if r % 10 == 0:
            print(f"{r + 1}/{len(rows)} positions, {time.time() - t0:.0f} s", flush=True)
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, rows=rows, ks=np.array(a.ks), budgets=np.array(a.budgets), trees=a.trees, visits=visits,
             picks=picks, p_net=p_nets, p_mlp=p_mlps, secs=secs)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
