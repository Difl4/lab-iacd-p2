"""Deaths within 30 turns, from the cutgate rows: does the cut head see a rider's death coming where cells-now does?

    python cutdeaths.py results/cutgate_X.json NET [--games FOLDER] [--least CELLS]

hardcases.py's test 2 scored the forecast from a run's eval.json; this one reads the warning rows cutgate stored
(every 20th turn of the test games, each rider alive, horizon 30) and the games themselves for who is dead or
without a cell 30 turns on. The signals on the same rows: cells now (fewer = riskier), the 10-turn trend, the race
flag, territory share lost, the forecast's predicted cells at 30 (share kept x cells now), the cut head's expected
lost cells (sum, and as a share of cells now). AUC against death, with a bootstrap over games, as differences to
cells now; all riders and the riders with at least --least cells (the deaths with space, the rare ones).
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hardcases import auc  # noqa: E402

GAMES = Path.home() / "lab-iacd-data" / "rootcnn" / "games"


def death_rows(warnings, games, net):
    """One row per (game, t, rider) warning row at horizon 30 that the game can answer: dead = the rider is not alive,
    or has no territory cell, 30 turns later. `games` maps a seed to its arrays (alive, vor)."""
    rows = []
    for w in warnings:
        if w["k"] != 30 or w["game"] not in games:
            continue
        g = games[w["game"]]
        t, i = w["t"], w["rider"]
        if t + 30 >= len(g["alive"]) or (t + 30) // 10 >= len(g["vor"]):
            continue
        cells = int((g["vor"][t // 10] == i).sum())
        prev = int((g["vor"][t // 10 - 1] == i).sum()) if t >= 10 else cells
        later = int((g["vor"][(t + 30) // 10] == i).sum())
        dead = (not bool(g["alive"][t + 30][i])) or later == 0
        rows.append(dict(game=w["game"], t=t, rider=i, dead=dead, cells=cells, trend=cells / max(prev, 1),
                         race=w["race"], territory=w["territory"], **{"predicted 30": cells * (1 - w[net]),
                         "cut head": w[net + " cut head"], "cut head share": w[net + " cut head"] / max(cells, 1)}))
    return rows


def table(rows, rng):
    y = np.array([r["dead"] for r in rows]); games = np.array([r["game"] for r in rows])
    risk = {"cells now": -np.array([r["cells"] for r in rows], float),
            "trend": -np.array([r["trend"] for r in rows]),
            "race flag": np.array([r["race"] for r in rows], float),
            "territory share lost": np.array([r["territory"] for r in rows], float),
            "forecast: cells at 30": -np.array([r["predicted 30"] for r in rows]),
            "cut head: lost cells": np.array([r["cut head"] for r in rows]),
            "cut head: lost share": np.array([r["cut head share"] for r in rows])}
    ids = np.unique(games); by = {g: np.flatnonzero(games == g) for g in ids}
    base = {k: auc(y, v) for k, v in risk.items()}
    boots = {k: [] for k in risk}
    for _ in range(300):
        idx = np.concatenate([by[g] for g in rng.choice(ids, len(ids))])
        a = auc(y[idx], risk["cells now"][idx])
        for k, v in risk.items():
            boots[k].append(auc(y[idx], v[idx]) - a)
    return len(y), int(y.sum()), len(ids), base, {k: np.percentile(v, [2.5, 97.5]) for k, v in boots.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("net", help="the model's key in the rows, e.g. run5_29079")
    ap.add_argument("--games", default=str(GAMES))
    ap.add_argument("--least", type=int, default=100)
    a = ap.parse_args()
    warnings = json.load(open(a.results))["warnings"]
    seeds = {w["game"] for w in warnings}
    games = {}
    for p in glob.glob(a.games + "/*.npz"):
        d = np.load(p)
        if int(d["seed"]) in seeds:
            games[int(d["seed"])] = dict(alive=d["alive"], vor=d["vor"])
    rows = death_rows(warnings, games, a.net)
    rng = np.random.default_rng(0)
    for name, sel in (("all riders", rows), (f"riders with >= {a.least} cells", [r for r in rows if r["cells"] >= a.least])):
        n, dead, ng, base, ci = table(sel, rng)
        print(f"{name}: dead or without a cell 30 turns on: {dead} of {n} rider-positions, {ng} games; AUC "
              f"(difference to cells now, 95% bootstrap over games):")
        for k in base:
            print(f"   {k:24s} {base[k]:.3f}  ({ci[k][0]:+.3f}, {ci[k][1]:+.3f})")


if __name__ == "__main__":
    main()
