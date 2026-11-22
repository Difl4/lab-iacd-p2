"""Paired report keyed by the full seat (module:function), so two students of one module stay apart: per game each
seat's mean rank, then base - seat (> 0 = the seat ahead of the base) with a 95% t-interval over games.

    python gate_report.py DIR... --base agents.mcts.play:play
"""
import argparse
import glob
import json
import os

import numpy as np

T975 = ((1, 12.71), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042),
        (40, 2.021), (60, 2.000), (120, 1.980))


def tcrit(df):
    """The two-sided 95% t value for df degrees of freedom (the next tabulated df up; 1.96 beyond)."""
    for n, t in T975:
        if df <= n:
            return t
    return 1.96


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    per = []
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, "seed_*.json"))):
            g = json.load(open(f))
            for res in g["results"]:
                m = {}
                for e, r in zip(g["lineup"], res):
                    m.setdefault(e, []).append(r["rank"])
                per.append({e: np.mean(v) for e, v in m.items()})
    seats = sorted({e for p in per for e in p})
    print(f"{len(per)} games")
    for e in seats:
        print(f"  mean rank {e:50s} {np.mean([p[e] for p in per if e in p]):.2f}")
    for e in seats:
        if e == a.base:
            continue
        d = np.array([p[a.base] - p[e] for p in per if e in p and a.base in p])
        h = tcrit(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"  {e:50s} {d.mean():+.2f} [{d.mean() - h:+.2f}, {d.mean() + h:+.2f}]  n={len(d)}")
