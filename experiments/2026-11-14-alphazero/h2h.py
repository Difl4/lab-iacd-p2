"""Head-to-head of two nets (the promotion gate): each game has one tree per net (each models every rider with its own
net) and every rider plays the move of its own net's tree; the leaves of all games' trees of one net are evaluated
in one batch. No noise, most visited move. Each seed twice with the seats swapped (A B A B, then B A B A, shuffled
by the seed), so start positions cancel. Score per seed pair: mean rank of A's seats minus B's (in places: negative =
A better). Every game stored whole in OUT/.

    python h2h.py A.pt B.pt OUT --seeds 20 [--first 8000000 --sims 64 --size 32 --riders 4]
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch

import game as G
import selfplay as S


def play(nets, seeds, a, dev, out, cfgs=None, sims=None):
    """cfgs: per side (c_puct, fpu reduction), default selfplay.SEARCH; sims: per side, default a.sims."""
    cfgs = cfgs or [S.SEARCH, S.SEARCH]
    sims = sims or [a.sims, a.sims]
    games = []
    for sd in seeds:
        for swap in (0, 1):
            seats = [k % 2 for k in range(a.riders)]
            random.Random(sd).shuffle(seats)
            if swap:
                seats = [1 - s for s in seats]
            st = G.new_game(a.size, a.riders, np.random.default_rng(sd))
            games.append(dict(seed=sd, swap=swap, seats=np.array(seats), st=st,
                              roots=[S.Node(dict(st, **{k: np.copy(st[k]) for k in st if k != "turn"}), cfgs[j]) for j in (0, 1)],
                              moves=[], start=np.concatenate([st["heads"], st["heading"][:, None]], 1).copy()))
    live = list(games)
    while live:
        for sim in range(max(sims) + 1):
            for k in (0, 1):
                if sim > sims[k]:
                    continue
                need, paths = [], []
                for g in live:
                    path, leaf = S.descend(g["roots"][k])
                    if leaf.terminal:
                        S.backup(path, leaf.V)
                    else:
                        need.append(leaf); paths.append(path)
                if need:
                    S.evaluate(nets[k], need, dev)
                    for leaf, path in zip(need, paths):
                        S.backup(path, leaf.V)
        nxt = []
        for g in live:
            st = g["st"]
            R = len(st["alive"])
            moves = np.zeros(R, np.int32)
            for i in range(R):
                root = g["roots"][g["seats"][i]]
                if not root.act[i]:
                    continue
                n = root.N[i] * root.legal[i]
                moves[i] = int(np.argmax(n)) if n.sum() > 0 else (int(np.argmax(root.legal[i])) if root.legal[i].any() else 0)
            g["moves"].append(moves.copy())
            st["turn"] = G.step_active(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["death"],
                                       st["turn"], moves)
            before = st["sealed"].copy()
            G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], st["turn"], True)
            if G.active_count(st["alive"], st["sealed"]) == 0 or st["turn"] >= a.size * a.size:
                g["death"] = G.final_death(st["alive"], st["sealed"], st["death"], st["fixed"])
                g["places"] = G.places(g["death"], np.ones(R, np.bool_))
                np.savez_compressed(out / f"{g['seed']}_{g['swap']}.npz", start=g["start"], moves=np.array(g["moves"]),
                                    seats=g["seats"], death=g["death"], places=g["places"], size=a.size, sims=a.sims)
                continue
            for k in (0, 1):
                kid = g["roots"][k].kids.get(moves.tobytes())
                if kid is not None and (st["sealed"] == before).all() and kid.P is not None:
                    g["roots"][k] = kid
                else:
                    g["roots"][k] = S.Node(dict(st, **{x: np.copy(st[x]) for x in st if x != "turn"}), cfgs[k])
            nxt.append(g)
        live = nxt
    return games


def score(games, riders):
    """Per seed: places of A's seats minus B's, averaged over the swapped pair (places: 1 best .. riders worst)."""
    by = {}
    for g in games:
        place = 1 + (riders - 1) * (1 - g["places"])          # game.places' score -> a rank, 1 = outlived everyone
        by.setdefault(g["seed"], []).append(place[g["seats"] == 0].mean() - place[g["seats"] == 1].mean())
    d = np.array([np.mean(v) for v in by.values()])
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), d.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--first", type=int, default=8_000_000)
    ap.add_argument("--sims", type=int, default=64); ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--riders", type=int, default=4)
    for side in ("a", "b"):                       # per-side search settings (the search tuning: same net, two searches)
        ap.add_argument(f"--{side}-sims", type=int); ap.add_argument(f"--{side}-cpuct", type=float)
        ap.add_argument(f"--{side}-fpu", type=float)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S.HALF = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7
    nets = [S.load_net(a.a, dev), S.load_net(a.b, dev)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfgs = [(getattr(a, f"{s}_cpuct") or S.C_PUCT, getattr(a, f"{s}_fpu") or 0.0) for s in ("a", "b")]
    sims = [getattr(a, f"{s}_sims") or a.sims for s in ("a", "b")]
    games = play(nets, list(range(a.first, a.first + a.seeds)), a, dev, out, cfgs, sims)
    m, lo, hi, d = score(games, a.riders)
    r = {"a": a.a, "b": a.b, "a_search": [cfgs[0], sims[0]], "b_search": [cfgs[1], sims[1]], "a_minus_b": m, "low": lo, "high": hi, "per_seed": d, "games": len(games),
         "seconds": time.time() - t0}
    json.dump(r, open(out / "result.json", "w"))
    print(json.dumps({k: v for k, v in r.items() if k != "per_seed"}), flush=True)


if __name__ == "__main__":
    main()
