"""mm_brs_chambers against mm_brs_fast: 4 seats each in the same 8-rider games on 128², 0.25 s per move.

    caffeinate -i python experiments/2026-12-02-mm-chambers/run.py [--games 12] [--workers 6]

A game whose file exists is not played again; `touch results/STOP` starts no more. A game with a call longer than
GAP_S (the machine slept) is not saved. Seats alternate, swapped in odd seeds. Games stop for a rider once sealed
(`stop_sealed`), as in 2026-11-17-mm-all-versions.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

AGENTS = ("mm_brs_chambers", "mm_brs_fast")
GAP_S = 3.0


def game(seed):
    from agents.mm_paranoid_all import search as minimax
    from tron.evaluate import load, play_recorded
    out = HERE / "results" / f"seed_{seed}.json"
    if out.exists() or (HERE / "results" / "STOP").exists():
        return None
    minimax.TIME_LIMIT = 0.25
    slowest = [0.0]

    def timed(play):
        def call(*args):
            start = time.time()
            move = play(*args)
            slowest[0] = max(slowest[0], time.time() - start)
            return move
        return call

    names = [AGENTS[(i + seed) % 2] for i in range(8)]
    plays = [timed(load(f"agents.{name}.play:play")) for name in names]
    seats, moves = play_recorded(plays, 128, 2000, seed, 1.0, stop_sealed=True)
    if slowest[0] < GAP_S:
        out.write_text(json.dumps({"seed": seed, "names": names, "seats": seats, "moves": moves,
                                   "slowest": slowest[0]}, default=lambda x: x.tolist()))
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=6_100_000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    game_seeds = range(a.first_seed, a.first_seed + a.games)
    for name in AGENTS:
        __import__(f"agents.{name}.play")                    # compile once, before games race for the cache
    with ProcessPoolExecutor(a.workers) as pool:
        for seed in pool.map(game, game_seeds):
            print(seed, flush=True)


if __name__ == "__main__":
    main()
