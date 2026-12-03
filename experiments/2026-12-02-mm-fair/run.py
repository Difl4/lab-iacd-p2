"""mm_brs_fair against mm_brs_fast: 4 seats each (alternating) in the same 8-rider games on 128², `stop_sealed`.

    caffeinate -i python experiments/2026-12-02-mm-fair/run.py --w 4 --depth 1 --games 140    # fixed depth, no clock
    caffeinate -i python experiments/2026-12-02-mm-fair/run.py --w 4 --seconds 0.25 --games 24 --first-seed 6400000

Prints one line and appends it to results/runs.jsonl: positive difference = mm_brs_fair ahead, in ranks, with a 95%
interval that resamples games. Other heavy processes must not be running when --seconds is used.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ["NUMBA_NUM_THREADS"] = "1"
AGENTS = ("mm_brs_fair", "mm_brs_fast")


def game(args):
    seed, w, depth, seconds = args
    from agents.mm_brs_fair import search as fair
    from agents.mm_paranoid_all import search as minimax
    from tron.evaluate import load, play_recorded
    fair.W = w
    if depth:
        minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, depth
    else:
        minimax.TIME_LIMIT = seconds
    names = [AGENTS[(i + seed) % 2] for i in range(8)]
    seats, moves = play_recorded([load(f"agents.{a}.play:play") for a in names], 128, 2000, seed,
                                 1e9 if depth else 1.0, stop_sealed=True)
    return {"seed": seed, "names": names, "seats": [{k: s[k] for k in ("rank", "survived", "sealed", "incidents")} for s in seats],
            "slowest": max(max(s["times"], default=0.0) for s in seats), "moves": moves}


def mean(g, agent, key="rank"):
    return float(np.mean([s[key] for s, n in zip(g["seats"], g["names"]) if n == agent]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.25)
    ap.add_argument("--games", type=int, default=140)
    ap.add_argument("--first-seed", type=int, default=6_300_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep", help="write the games (with moves) to this file")
    a = ap.parse_args()
    jobs = [(a.first_seed + i, a.w, a.depth, a.seconds) for i in range(a.games)]
    with ProcessPoolExecutor(a.workers) as pool:
        games = list(pool.map(game, jobs))
    if a.keep:
        Path(a.keep).write_text("\n".join(map(json.dumps, games)))
    fair, fast = (np.array([mean(g, n) for g in games]) for n in AGENTS)
    diff = fast - fair
    boot = diff[np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
    line = json.dumps({"w": a.w, "depth": a.depth or None, "seconds": None if a.depth else a.seconds,
                       "games": a.games, "first_seed": a.first_seed, "fair": round(fair.mean(), 2),
                       "fast": round(fast.mean(), 2), "difference": round(diff.mean(), 2),
                       "ci": [round(x, 2) for x in np.percentile(boot, [2.5, 97.5])],
                       "ahead": int((diff > 0).sum()), "behind": int((diff < 0).sum()),
                       "incidents": sum(s["incidents"] for g in games for s in g["seats"]),
                       "slowest": None if a.depth else round(max(g["slowest"] for g in games), 2)})
    print(line)
    with open(HERE / "results" / "runs.jsonl", "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
