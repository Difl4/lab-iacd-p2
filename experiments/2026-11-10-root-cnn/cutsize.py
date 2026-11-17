"""Territory size next to the cut gate's warning rows: is a warning score the size of the territory in disguise?

    python cutsize.py results/cutgate_X.json NET [--games FOLDER]

cutgate's warning rows carry each signal per (game, turn, rider, horizon) but not the rider's territory size, and
two signals scale with it in opposite ways: the cut head's sum grows with the territory, a share of it shrinks. This
reads the rows and the games, adds the size (the rider's Voronoi cells) and its reach (free cells it can get to),
and ranks the cases (cutgate.ranking) by: the race rule, territory share, size, reach, the forecast's share lost and
its sum (share x size), the cut head's sum and its share (sum / size) — pooled per horizon, then within size strata
(a pooled ranking can hide opposite slopes: 2026-11-12, the forecast at 0.50 pooled, 0.75-0.83 in the middle sizes
and inverted at both ends), then within the rows the race rule flags and the rows it does not (the uncontested
cases: territory lost with nobody nearer, the seals).
"""

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cutgate import ranking  # noqa: E402
from labels import reach  # noqa: E402

BINS = ((20, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 10 ** 9))


def sizes_of(warnings, games):
    """Territory size and reach of each warning row's rider at its turn; `games` maps a seed to its arrays."""
    size, can = np.zeros(len(warnings)), np.zeros(len(warnings))
    by_game = collections.defaultdict(list)
    for i, w in enumerate(warnings):
        by_game[w["game"]].append(i)
    for seed, idx in by_game.items():
        g = games[seed]
        laid, vor, heads = g["laid"], g["vor"], g["heads"]
        cache = {}
        for i in idx:
            key = (warnings[i]["t"], warnings[i]["rider"])
            if key not in cache:
                t, r = key
                board = ((laid >= 0) & (laid <= t)).astype(np.uint8)
                cache[key] = (int((vor[t // 10] == r).sum()), int(reach(board, heads[t][r].astype(np.int64)).sum()))
            size[i], can[i] = cache[key]
    return size, can


def strata(rows, size, keys, bins=BINS, ks=(10, 30, 100), least=10):
    """Per size bin and horizon: the rows, the cases and each key's ranking of them (None under `least` cases)."""
    k = np.array([r["k"] for r in rows])
    y = np.array([r["case"] for r in rows], np.bool_)
    out = {}
    for lo, hi in bins:
        out[(lo, hi)] = {}
        for kk in ks:
            m = (k == kk) & (size >= lo) & (size < hi)
            cell = dict(rows=int(m.sum()), cases=int(y[m].sum()))
            for key in keys:
                s = np.array([r[key] for r in rows], float)
                ok = m & ~np.isnan(s)
                cell[key] = ranking(s[ok], y[ok]) if y[ok].sum() >= least and (~y[ok]).sum() >= least else None
            out[(lo, hi)][kk] = cell
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("net", help="the model's key in the rows, e.g. run5_29079")
    ap.add_argument("--games", default=str(Path.home() / "lab-iacd-data" / "rootcnn" / "games"))
    a = ap.parse_args()
    W = json.load(open(a.results))["warnings"]
    seeds = {w["game"] for w in W}
    games = {}
    for p in glob.glob(a.games + "/*.npz"):
        d = np.load(p)
        if int(d["seed"]) in seeds:
            games[int(d["seed"])] = dict(laid=d["laid"], vor=d["vor"], heads=d["heads"])
    size, can = sizes_of(W, games)
    for w, s, c in zip(W, size, can):
        w["size"], w["reach"] = s, c
        w["forecast sum"] = w[a.net] * s
        w["cut head share"] = w[a.net + " cut head"] / max(s, 1)
    keys = ["race", "territory", "size", "reach", a.net, "forecast sum", a.net + " cut head", "cut head share"]
    k = np.array([w["k"] for w in W]); y = np.array([w["case"] for w in W], np.bool_)
    race = np.array([w["race"] for w in W], float)
    print(f"{len(W)} rows, {y.sum()} cases; ranking of the cases per horizon 10 / 30 / 100")
    for key in keys:
        s = np.array([w[key] for w in W], float)
        vals = [ranking(s[(k == kk) & ~np.isnan(s)], y[(k == kk) & ~np.isnan(s)]) for kk in (10, 30, 100)]
        print(f"   {key:22s} " + " ".join(f"{v:.3f}" for v in vals))
    print("within size strata (rows with the rider's territory in the bin): " + " | ".join(keys))
    for (lo, hi), per_k in strata(W, size, keys).items():
        for kk, cell in per_k.items():
            if cell["cases"] < 10:
                continue
            print(f"   size {lo:4d}-{min(hi, 99999):5d} k={kk:3d} rows {cell['rows']:6d} cases {cell['cases']:5d}: " +
                  " ".join("  -  " if cell[key] is None else f"{cell[key]:.3f}" for key in keys))
    for flag, name in ((1, "race flag 1 (another rider nearer to some of its territory)"), (0, "race flag 0 (nobody nearer: the seals)")):
        print(f"rows with {name}:")
        for kk in (10, 30, 100):
            m = (k == kk) & ((race > 0.5) == bool(flag))
            print(f"   k={kk:3d} rows {m.sum():6d} cases {y[m].sum():5d} ({100 * y[m].sum() / max(y[k == kk].sum(), 1):.0f}% of the horizon's): " +
                  " ".join(f"{key} {ranking(np.array([w[key] for w in W], float)[m & ~np.isnan([w[key] for w in W])], y[m & ~np.isnan([w[key] for w in W])]):.3f}"
                           for key in ("territory", a.net, a.net + " cut head", "cut head share")))


if __name__ == "__main__":
    main()
