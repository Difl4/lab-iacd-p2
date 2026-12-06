"""Paired games, one at a time: mm_brs_par (all cores) against mm_brs_fast, 4 seats each (alternating by seed) in
the same 8-rider games on 128² at 0.75 s, `stop_sealed`, as experiments/2026-12-05-mm-learned-leaf/run.py.

    MM_THREADS=8 caffeinate -i python run.py --label par8_125 --seconds 1.25 --games 5 --keep results/par8_125.jsonl

The parallel agent takes every core while it thinks, so games never run side by side and nothing heavy may run
alongside. Positive difference = A ahead (in places), with a 95% interval that resamples games.
One line per run in results/runs.jsonl. With --keep, each game is written as it ends and a stopped run resumes.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def game(args):
    seed, entries, depth, seconds = args
    from agents.mm_paranoid_all import search as minimax
    from tron.engine import MOVE_LIMIT_S
    from tron.evaluate import load, play_recorded
    if depth:
        minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, depth
    else:
        minimax.TIME_LIMIT = seconds
    names = [entries[(i + seed) % 2] for i in range(8)]
    seats, moves = play_recorded([load(e) for e in names], 128, 2000, seed, 1e9 if depth else MOVE_LIMIT_S, stop_sealed=True)
    return {"seed": seed, "names": names,
            "seats": [{k: s[k] for k in ("rank", "survived", "sealed", "incidents")} for s in seats],
            "slowest": max(max(s["times"], default=0.0) for s in seats), "moves": moves}


def mean(g, entry):
    return float(np.mean([s["rank"] for s, n in zip(g["seats"], g["names"]) if n == entry]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--a", default="agents.mm_brs_par.play:play")
    ap.add_argument("--b", default="agents.mm_brs_fast.play:play")
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.75)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=8_300_000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--keep", help="write the games (with moves) to this file")
    a = ap.parse_args()
    entries = (a.a, a.b)
    jobs = [(a.first_seed + i, entries, a.depth, a.seconds) for i in range(a.games)]
    keep = Path(a.keep) if a.keep else None
    done = {}
    if keep and keep.exists():                     # games already played (one per line): not played again
        done = {g["seed"]: g for g in map(json.loads, keep.read_text().splitlines()) if g}
    with ProcessPoolExecutor(a.workers) as pool, (keep.open("a") if keep else nullcontext()) as out:
        futures = [pool.submit(game, j) for j in jobs if j[0] not in done]
        for f in as_completed(futures):
            g = f.result()
            done[g["seed"]] = g
            if out:
                out.write(json.dumps(g) + "\n")
                out.flush()
    games = [done[j[0]] for j in jobs]
    ra, rb = (np.array([mean(g, e) for g in games]) for e in entries)
    diff = rb - ra
    boot = diff[np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
    line = json.dumps({"label": a.label, "a": a.a, "b": a.b, "threads": os.environ.get("MM_THREADS"),
                       "depth": a.depth or None, "seconds": None if a.depth else a.seconds,
                       "games": a.games, "first_seed": a.first_seed, "rank_a": round(ra.mean(), 2),
                       "rank_b": round(rb.mean(), 2), "difference": round(diff.mean(), 2),
                       "ci": [round(x, 2) for x in np.percentile(boot, [2.5, 97.5])],
                       "ahead": int((diff > 0).sum()), "behind": int((diff < 0).sum()),
                       "incidents": sum(s["incidents"] for g in games for s in g["seats"]),
                       "slowest": round(max(g["slowest"] for g in games), 3)})
    print(line)
    with open(HERE / "results" / "runs.jsonl", "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
