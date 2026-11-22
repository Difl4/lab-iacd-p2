"""Candidate nets in place of net1, on move quality (22 Nov, Tiago: a net1-like net on better data): reference set v2
half B (A picked each candidate's training checkpoint), the current best's search (main's settings + the sharp
opening's root prior, k_at(turn, 1.5, 0.5); a FOREST of TREES trees at the tournament budget per tree,
MCTS_BUDGET_MODEL) with each net in turn as play_s15_05_net would use it (priors at every node, opponents, the root
blend), the same seeds for every net (paired). Pass (z = 2) and regret as tune_k.py, each net's difference to net1.

    MCTS_BUDGET_MODEL=budget_desktop.json python tune_net.py OUT.npz NET.npz ... [--half B --trees 8 --seeds 2]
"""
import argparse
import time
from pathlib import Path

import numpy as np

from tune_k import PHASES, V, as_ours, prevs, fovea_root, nb_net_input, nb_net_policy, P
from agent import k_at
from agents.mcts.standard import load_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--half", default="B")
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    base = P.net("MCTS_NET")
    arms = [("net1", base)]
    for path in a.nets:
        crop, w = load_net(path)
        arms.append((Path(path).stem, (w, crop) + tuple(base[2:])))
    table, options = P.straight("MCTS_NET"), P.knobs(P.seat_of("MCTS_NET"))
    mlp = fovea_root.load(str(Path(P.__file__).resolve().parent / "weights" / "fovea_u4_drift.npz"))
    forest = P.new_forest(a.trees, P.CAPACITY, 0)
    p = V.positions(a.half)
    prev = prevs(a.half)
    n = a.limit or len(p["turn"])
    picks = np.zeros((n, len(arms), a.seeds), np.int64)
    t0 = time.time()
    for j in range(n):
        b, hd, hg, al, pv = as_ours(p, prev, j)
        it = P.budget_draw(b, hd, None, al)
        k = k_at(int(p["turn"][j]), 1.5, 0.5)
        x = fovea_root.inputs(b, hd, hg, al, 0, nb_net_input(b, hd, hg, al, 0, fovea_root.CROP))
        p_mlp = fovea_root.policy(mlp, x)
        for c, (_, with_net) in enumerate(arms):
            pri = fovea_root.blend(nb_net_policy(with_net[0], nb_net_input(b, hd, hg, al, 0, with_net[1])), p_mlp, k)
            for s in range(a.seeds):
                P.clear_forest(forest, 1_000_003 * s + 7919 * j + 17)
                forest[5][:, 0, :] = pri
                P._search(forest, b, hd, hg, al, it, with_net, None, table, pv if table is not None else None,
                          options=options, shared=False)
                picks[j, c, s] = int(P.best_move(forest))
        if j % 25 == 0:
            print(f"{j + 1}/{n} positions, {time.time() - t0:.0f} s", flush=True)
    sub = {key: (v[:n] if hasattr(v, "__len__") and len(v) == len(p["turn"]) else v) for key, v in p.items()}
    turn = sub["turn"]
    ok = np.zeros(picks.shape, bool); reg = np.zeros(picks.shape)
    for c in range(len(arms)):
        for s in range(a.seeds):
            ok[:, c, s], reg[:, c, s] = V.judge(sub, picks[:, c, s], 2)
    okm, regm = ok.mean(2), reg.mean(2)
    print(f"half {a.half}, {n} positions, forest of {a.trees} at the budget model, {a.seeds} seeds; pass (z=2), "
          f"regret; difference to net1 with 95% interval over positions")
    for c, (name, _) in enumerate(arms):
        dp, dr = okm[:, c] - okm[:, 0], regm[:, c] - regm[:, 0]
        ep, er = 1.96 * dp.std(ddof=1) / np.sqrt(n), 1.96 * dr.std(ddof=1) / np.sqrt(n)
        print(f"{name}: pass {okm[:, c].mean():.3f} regret {regm[:, c].mean():.4f} | pass vs net1 {dp.mean():+.4f} "
              f"[{dp.mean() - ep:+.4f}, {dp.mean() + ep:+.4f}] regret vs net1 {dr.mean():+.4f} [{dr.mean() - er:+.4f}, "
              f"{dr.mean() + er:+.4f}] | " + " | ".join(
                  f"t{lo}-{hi if hi < 10 ** 6 else ''}: {okm[(turn >= lo) & (turn < hi), c].mean():.3f}"
                  for lo, hi in PHASES), flush=True)
    np.savez(a.out, picks=picks, names=np.array([x for x, _ in arms]), ok=ok, regret=reg, turn=turn)


if __name__ == "__main__":
    main()
