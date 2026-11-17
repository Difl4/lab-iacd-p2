"""Why are the loop's steps small? Two measurements at positions from a run's recent self-play games, with one net:
1. the search's margin over the net: at each active rider, the net's prior vs the root visits of a full search
   (--full-sims, no noise): how often the most visited move differs from the prior's top move, and KL(visits||prior);
2. the noise ceiling of the value: K continuations of each position with the self-play settings (PCR, noise,
   temperature as in selfplay.py; the turn counts from the stored turn), every active rider's place among the riders
   alive at the position. Within-position variance of the place = noise no value net can remove; the net's value
   against the continuations' mean = what it could still learn; the total = the value MSE the trainer sees.

4. the territory leaf value of our MCTS (agents.mcts.standard.leaf_value: territory rank blended with the territory
   share) and its rank-only part, at the same positions on the same scale, raw and linearly calibrated (least
   squares on these positions; the net gets the same calibration), so the net's value is judged against the
   hand-made leaf it should replace. Per-rider arrays in OUT.npz.

3. the value targets' weights: the error of the net's value and of the fast / full search's root value against the
   true expected place (squared error to the K-mean minus the mean's own noise), and the inverse-error weight of
   each against one game's outcome (best_weight_*: the share the estimate should get in a mixed value target).

    python noise.py RUN NET OUT.json [--positions 64 --k 8 --sims 32 --full-sims 192 --full-frac 0.25]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import game as G
import selfplay as S
from agents.mcts.standard import leaf_value          # noqa: E402  (game.py put the repo on the path)
from tron.standard.features import territory          # noqa: E402


def positions(run, count, rng):
    files = sorted(Path(run).glob("games_*/*.npz"), key=lambda f: f.stat().st_mtime)[-300:]
    out = []
    for f in rng.choice(files, count, replace=False):
        d = np.load(f)
        n = int(d["size"])
        t = int(rng.integers(0, len(d["bits"])))
        st = dict(board=np.unpackbits(d["bits"][t])[: n * n].reshape(n, n).astype(np.uint8), heads=d["heads"][t].copy(),
                  heading=d["heading"][t].copy(), alive=d["alive"][t].copy(), sealed=d["sealed"][t].copy(),
                  death=np.full(len(d["alive"][t]), -1, np.int32), fixed=np.full(len(d["alive"][t]), -1, np.int32),
                  turn=int(d["turn"][t]))
        # sealed riders' death turns: as the game fixed them (their filler death, stored in the final deaths)
        st["fixed"][st["sealed"]] = d["death"][st["sealed"]]
        st["death"][~st["alive"]] = d["death"][~st["alive"]]
        if (st["alive"] & ~st["sealed"]).sum() >= 2:
            out.append((str(f.name), t, st))
    return out


def copy(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def search(roots, net, dev, sims, rng, noise):
    for sim in range(sims + 1):
        need, paths = [], []
        for r in roots:
            path, leaf = S.descend(r)
            if leaf.terminal:
                S.backup(path, leaf.V)
            else:
                need.append(leaf); paths.append(path)
        if need:
            S.evaluate(net, need, dev)
            for leaf, path in zip(need, paths):
                S.backup(path, leaf.V)
        if sim == 0 and noise:
            for r in roots:
                if r.P is not None and not r.terminal:
                    r.P = S.noisy(r.Praw, r.legal, r.act, rng)


def continue_games(starts, net, dev, a, rng):
    """Play every start to the end with the self-play settings; returns final death turns."""
    live = [dict(st=copy(s), k=k) for k, s in enumerate(starts)]
    deaths = [None] * len(starts)
    while live:
        full = [a.full_frac <= 0 or rng.random() < a.full_frac for _ in live]
        roots = [S.Node(copy(g["st"])) for g in live]
        # one batched search per budget class
        for budget in sorted(set(a.full_sims if f else a.sims for f in full)):
            idx = [i for i, f in enumerate(full) if (a.full_sims if f else a.sims) == budget]
            search([roots[i] for i in idx], net, dev, budget, rng, noise=True)
        nxt = []
        for g, root in zip(live, roots):
            st = g["st"]
            R = len(st["alive"])
            moves = np.zeros(R, np.int32)
            for i in np.flatnonzero(root.act):
                n = root.N[i] * root.legal[i]
                if n.sum() == 0:
                    moves[i] = int(np.argmax(root.legal[i])) if root.legal[i].any() else 0
                elif st["turn"] < a.temp_turns:
                    moves[i] = rng.choice(3, p=n / n.sum())
                else:
                    moves[i] = int(np.argmax(n))
            st["turn"] = G.step_active(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["death"],
                                       st["turn"], moves)
            G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], st["turn"], True)
            if G.active_count(st["alive"], st["sealed"]) == 0 or st["turn"] >= a.size * a.size:
                deaths[g["k"]] = G.final_death(st["alive"], st["sealed"], st["death"], st["fixed"])
            else:
                nxt.append(g)
        live = nxt
    return deaths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("net"); ap.add_argument("out")
    ap.add_argument("--positions", type=int, default=64); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--sims", type=int, default=32); ap.add_argument("--full-sims", type=int, default=192)
    ap.add_argument("--full-frac", type=float, default=0.25); ap.add_argument("--temp-turns", type=int, default=15)
    ap.add_argument("--size", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S.HALF = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7
    net = S.load_net(a.net, dev)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    pos = positions(a.run, a.positions, rng)
    # 1. the search's margin
    roots = [S.Node(copy(st)) for _, _, st in pos]
    S.evaluate(net, roots, dev)
    prior = [r.Praw.copy() for r in roots]
    netv = [r.V.copy() for r in roots]
    search(roots, net, dev, a.full_sims, rng, noise=False)
    fast = [S.Node(copy(st)) for _, _, st in pos]                 # the fast turns' search (no noise), same positions
    search(fast, net, dev, a.sims, rng, noise=False)
    rootq = lambda r: r.W.sum(1) / np.maximum(r.N.sum(1), 1)     # noqa: E731  the search's value per rider (all-R scale)
    fullv, fastv = [rootq(r) for r in roots], [rootq(r) for r in fast]
    changed, kls, rows = 0, [], 0
    for r, p in zip(roots, prior):
        for i in np.flatnonzero(r.act):
            if r.legal[i].sum() < 2:
                continue
            v = r.N[i] * r.legal[i]; v = v / v.sum()
            changed += int(np.argmax(v) != np.argmax(p[i])); rows += 1
            m = v > 0
            kls.append(float((v[m] * np.log(v[m] / np.maximum(p[i][m], 1e-9))).sum()))
    # 2. the noise ceiling: K continuations of every position
    starts = [st for _, _, st in pos for _ in range(a.k)]
    deaths = continue_games(starts, net, dev, a, rng)
    within, learn, total, nets = [], [], [], []
    err = {"net": [], "fast": [], "full": []}
    per = {k: [] for k in ("net", "fast", "full", "terr", "terr_rank", "mean", "within")}
    for p, (name, t, st) in enumerate(pos):
        among = st["alive"]
        act = st["alive"] & ~st["sealed"]
        pl = np.array([G.places(deaths[p * a.k + j], among) for j in range(a.k)])     # (K, R)
        for i in np.flatnonzero(act):
            x = pl[:, i]
            # the net's own value at the position, on the same scale (place among the riders alive there)
            dead = (~st["alive"]).sum(); nal = st["alive"].sum(); R = len(among)
            conv = lambda g: (g * (R - 1) - dead) / max(1, nal - 1)   # noqa: E731  all-R scale -> place among the living
            vnet = conv(netv[p][i])
            within.append(x.var(ddof=1)); learn.append((vnet - x.mean()) ** 2); total.append(((vnet - x) ** 2).mean())
            for k, v in (("net", vnet), ("fast", conv(fastv[p][i])), ("full", conv(fullv[p][i]))):
                err[k].append((v - x.mean()) ** 2)
                per[k].append(v)
            # the territory leaf, as our MCTS scores a leaf (sealed riders count as alive: they still have cells)
            board = (st["board"] != 0).astype(np.int64)
            n0 = int(st["alive"].sum())
            per["terr"].append(leaf_value(board, st["heads"], st["alive"], st["alive"], i, n0))
            cnt = territory(board, st["heads"], st["alive"])
            others = [j for j in np.flatnonzero(st["alive"]) if j != i]
            better = sum(1.0 if cnt[j] > cnt[i] else 0.5 if cnt[j] == cnt[i] else 0.0 for j in others)
            per["terr_rank"].append((n0 - 1 - better) / max(1, n0 - 1))
            per["mean"].append(x.mean()); per["within"].append(x.var(ddof=1))
    r = {"net": a.net, "positions": len(pos), "k": a.k, "riders_measured": len(within),
         "search_top_move_changed": changed / max(1, rows), "search_kl_mean": float(np.mean(kls)), "search_rows": rows,
         "noise_within_var": float(np.mean(within)), "net_vs_mean_sq": float(np.mean(learn)),
         "net_total_mse": float(np.mean(total)), "place_var_uniform4": 5 / 36, "seconds": round(time.time() - t0)}
    # each estimate's error against the TRUE expected place: squared error to the K-mean minus that mean's own noise
    noise_mean = float(np.mean(within)) / a.k
    for k in err:
        e = max(1e-6, float(np.mean(err[k])) - noise_mean)
        r[f"err_{k}"] = e
        # inverse-error weighting of one game's outcome (error = the within-position variance) and this estimate
        r[f"best_weight_{k}"] = float(np.mean(within)) / (float(np.mean(within)) + e)
    R_ = {k: np.array(v, np.float64) for k, v in per.items()}
    np.savez(Path(a.out).with_suffix(".npz"), **R_)
    for k in ("net", "fast", "full", "terr", "terr_rank"):
        v, y = R_[k], R_["mean"]
        r[f"raw_err_{k}"] = max(1e-6, float(((v - y) ** 2).mean()) - noise_mean)
        A = np.stack([v, np.ones_like(v)], 1)
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        r[f"cal_err_{k}"] = max(1e-6, float(((A @ coef - y) ** 2).mean()) - noise_mean)
        r[f"corr_{k}"] = float(np.corrcoef(v, y)[0, 1])
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
