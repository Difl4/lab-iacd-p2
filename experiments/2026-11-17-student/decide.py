"""The night gate (19 Nov, Tiago: queue what worked best): from paired game files, keep playing or stop. Per game each
seat's mean rank; seat minus base over games with a 95% t-interval (gate_report.py's). 'stop' when SEAT is clearly
worse (interval below 0, in places ahead) than every base, or the games reach --cap; otherwise 'extend'.

    python decide.py DIR... --seat experiments.2026-11-17-student.agent:play --bases agents.mcts.play:play ... --cap 48
"""
import argparse
import glob
import json
import os

import numpy as np

from gate_report import tcrit


def per_game(dirs):
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "seed_*.json"))):
            g = json.load(open(f))
            for res in g["results"]:
                m = {}
                for e, r in zip(g["lineup"], res):
                    m.setdefault(e, []).append(r["rank"])
                out.append({e: float(np.mean(v)) for e, v in m.items()})
    return out


def ahead(games, seat, base):
    """(mean, lo, hi) of base rank - seat rank (> 0: the seat ahead), over games with both."""
    d = np.array([g[base] - g[seat] for g in games if seat in g and base in g])
    if len(d) < 2:
        return float(d.mean()) if len(d) else 0.0, -np.inf, np.inf
    h = tcrit(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def decide(games, seat, bases, cap):
    rows = {b: ahead(games, seat, b) for b in bases}
    worse = all(hi < 0 for _, _, hi in rows.values())
    return ("stop" if worse or len(games) >= cap else "extend"), rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--seat", required=True)
    ap.add_argument("--bases", nargs="+", required=True)
    ap.add_argument("--cap", type=int, default=48)
    a = ap.parse_args()
    g = per_game(a.dirs)
    verdict, rows = decide(g, a.seat, a.bases, a.cap)
    for b, (m, lo, hi) in rows.items():
        print(f"# {a.seat} vs {b}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] places ahead, {len(g)} games")
    print(verdict)
