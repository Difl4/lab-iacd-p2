"""Games for learning the minimax leaf: 8 copies of one minimax agent on 128², `stop_sealed`, written one line per game.

    python generate.py OUT.jsonl --games 1700 --depth 1 [--agent mm_brs_fast] [--first-seed 7000000] [--workers 8]
    python generate.py OUT.jsonl --games 100 --seconds 0.25

Each line: the seed, the agents, each seat's rank, sealed turn and survival, and the moves (tron.record's strings, so
tron.record.replay rebuilds any turn). Games already in OUT (by seed) are skipped, so a stopped run resumes;
`touch results/STOP` stops starting new games.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ["NUMBA_NUM_THREADS"] = "1"


def game(args):
    seed, agents, depth, seconds, value = args
    if value:
        os.environ["MM_VALUE"] = value
    from agents.mm_paranoid_all import search as minimax
    from tron.evaluate import load, play_recorded
    if depth:
        minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, depth
    else:
        minimax.TIME_LIMIT = seconds
    t = time.time()
    seats, moves = play_recorded([load(f"agents.{a}.play:play") for a in agents], 128, 2000, seed,
                                 1e9 if depth else 1.0, stop_sealed=True)
    return {"seed": seed, "agents": agents, "depth": depth, "seconds": None if depth else seconds,
            "ranks": [s["rank"] for s in seats], "sealed": [s["sealed"] for s in seats],
            "survived": [s["survived"] for s in seats], "incidents": [s["incidents"] for s in seats],
            "slowest": max(max(s["times"], default=0.0) for s in seats), "wall": round(time.time() - t, 1),
            "moves": moves}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--agent", default="mm_brs_fast")
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.25)
    ap.add_argument("--first-seed", type=int, default=7_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--value", default="", help="MM_VALUE for agents that read it (a weights file)")
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.open()}
    seeds = [s for s in range(a.first_seed, a.first_seed + a.games) if s not in done]
    stop = HERE / "results" / "STOP"
    jobs = iter((s, [a.agent] * 8, a.depth, a.seconds, a.value) for s in seeds)
    t0, finished = time.time(), 0
    with ProcessPoolExecutor(a.workers) as pool, out.open("a") as f:
        running = set()
        while True:
            while len(running) < a.workers and not stop.exists():
                job = next(jobs, None)
                if job is None:
                    break
                running.add(pool.submit(game, job))
            if not running:
                break
            ready, running = wait(running, return_when=FIRST_COMPLETED)
            for r in ready:
                f.write(json.dumps(r.result()) + "\n")
                f.flush()
                finished += 1
            if finished % 25 == 0 or not running:
                print(f"{finished}/{len(seeds)} games, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
