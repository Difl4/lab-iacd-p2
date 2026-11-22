"""The shared tree against the forest on move quality (21 Nov, Tiago: run it): reference set v2 (each move's value from
two 51,200-iteration searches; ../2026-11-13-foveated-mlp/score_v2.py), the current best's search (main's settings + the sharp
opening's root prior, k_at(turn, 1.5, 0.5)) at the tournament budget per tree (MCTS_BUDGET_MODEL, budget_draw) as
FOREST (TREES trees, root visits summed: play's) and SHARED (one tree, TREES workers of that budget each:
optimized.nb_shared_search_net), the same seeds for both (paired). Pass (z = 2) and regret as tune_k.py.

    MCTS_BUDGET_MODEL=budget_desktop.json python tune_shared.py OUT.npz [--halves A B --trees 8 --seeds 2 --limit N]
"""
import argparse
import time
from pathlib import Path

import numpy as np

from tune_k import PHASES, V, as_ours, prevs, fovea_root, nb_net_input, nb_net_policy, P
from agent import k_at
from agents.mcts.optimized import nb_shared_search_net, tree_seed


def priors(b, heads, heading, alive, turn, with_net, mlp):
    x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
    p_net = nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))
    return fovea_root.blend(p_net, fovea_root.policy(mlp, x), k_at(int(turn), 1.5, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--halves", nargs="+", default=["A", "B"])
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    T = a.trees
    with_net, table = P.net("MCTS_NET"), P.straight("MCTS_NET")
    options = P.knobs(P.seat_of("MCTS_NET"))
    mlp = fovea_root.load(str(Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    forest = P.new_forest(T, P.CAPACITY, 0)
    shared = P.new_forest(1, T * P.CAPACITY, 0)
    view = tuple(x[0] for x in shared)
    rows, sets = [], []
    t0 = time.time()
    for half in a.halves:
        p = V.positions(half)
        prev = prevs(half)
        n = a.limit or len(p["turn"])
        picks = np.zeros((n, 2, a.seeds), np.int64)
        iters = np.zeros(n, np.int64)
        secs = np.zeros((n, 2, a.seeds))
        for j in range(n):
            b, hd, hg, al, pv = as_ours(p, prev, j)
            iters[j] = it = P.budget_draw(b, hd, None, al)
            pri = priors(b, hd, hg, al, p["turn"][j], with_net, mlp)
            extra = dict(straight=table, prev=pv) if table is not None else {}
            for s in range(a.seeds):
                seed = 1_000_003 * s + 7919 * j + 17 + (0 if half == "A" else 5_000_011)
                P.clear_forest(forest, seed)
                forest[5][:, 0, :] = pri
                st = time.perf_counter()
                P._search(forest, b, hd, hg, al, it, with_net, None, table, pv if table is not None else None,
                          options=options, shared=False)
                secs[j, 0, s] = time.perf_counter() - st
                picks[j, 0, s] = int(P.best_move(forest))
                P.clear_forest(shared, seed)
                view[5][0, :] = pri
                rngs = np.array([[tree_seed(seed, w)] for w in range(T)], np.uint64)
                st = time.perf_counter()
                nb_shared_search_net(view, rngs, b, hd, hg, al, 0, it, *with_net, **options, **extra)
                secs[j, 1, s] = time.perf_counter() - st
                assert int(view[1][0]) == T * it
                picks[j, 1, s] = int(P.best_move(shared))
            if j % 25 == 0:
                print(f"half {half}: {j + 1}/{n} positions, {time.time() - t0:.0f} s", flush=True)
        sub = {key: (v[:n] if hasattr(v, "__len__") and len(v) == len(p["turn"]) else v) for key, v in p.items()}
        ok = np.zeros(picks.shape, bool); reg = np.zeros(picks.shape)
        for c in range(2):
            for s in range(a.seeds):
                ok[:, c, s], reg[:, c, s] = V.judge(sub, picks[:, c, s], 2)
        rows.append((ok, reg, sub["turn"], iters, secs, picks))
        sets.append(sub["set"])
    ok = np.concatenate([r[0] for r in rows]); reg = np.concatenate([r[1] for r in rows])
    turn = np.concatenate([r[2] for r in rows]); secs = np.concatenate([r[4] for r in rows])
    okm, regm = ok.mean(2), reg.mean(2)
    n = len(okm)
    print(f"halves {a.halves}, {n} positions, {T} trees/workers at the budget model, {a.seeds} seeds; pass (z=2), "
          f"regret; SHARED - FOREST with 95% interval over positions")
    for c, name in enumerate(("FOREST", "SHARED")):
        print(f"{name}: pass {okm[:, c].mean():.3f} regret {regm[:, c].mean():.4f} | "
              + " | ".join(f"t{lo}-{hi if hi < 10 ** 6 else ''}: {okm[(turn >= lo) & (turn < hi), c].mean():.3f}"
                           for lo, hi in PHASES))
    for what, m in (("pass", okm), ("regret", regm)):
        d = m[:, 1] - m[:, 0]
        e = 1.96 * d.std(ddof=1) / np.sqrt(n)
        print(f"{what}: SHARED - FOREST {d.mean():+.4f} [{d.mean() - e:+.4f}, {d.mean() + e:+.4f}]")
    print(f"wall time SHARED / FOREST median {np.median(secs[:, 1] / secs[:, 0]):.3f}")
    dis = (np.concatenate([r[5] for r in rows])[:, 0] != np.concatenate([r[5] for r in rows])[:, 1]).mean()
    print(f"different move: {dis:.3f} of searches")
    np.savez(a.out, ok=ok, regret=reg, turn=turn, secs=secs, iters=np.concatenate([r[3] for r in rows]),
             picks=np.concatenate([r[5] for r in rows]))


if __name__ == "__main__":
    main()
