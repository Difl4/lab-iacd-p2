"""How deep mm_brs_fast (one core) and mm_brs_par (MM_THREADS cores) search in 0.75 s (--seconds), on positions of real 128²
games with 8 riders (as experiments/2026-11-17-mm-opponent-table/depth.py, whose positions these are).

    MM_THREADS=8 python experiments/2026-12-06-mm-parallel/depth.py [--positions 30]

Positions come from games of 8 greedy_space riders (seeds 1, 2, ...), every 15 turns from turn 15, while at least 4
riders live and rider 0 is not sealed off. Each agent searches every position as rider 0 with its own budget (the
old ones 0.75 s, the new ones the adaptive clock); the depth is the last one that finished.
"""

import argparse
import importlib
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tron.encoding import from_game  # noqa: E402
from tron.engine import TronGame  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402

AGENTS = ["mm_brs_fast", "mm_brs_par"]


def positions(count):
    from agents.greedy_space.play import play
    out, seed = [], 1
    while len(out) < count:
        game = TronGame(8, 128, seed=seed)
        while not game.over and len(game.alive) >= 4:
            if game.turn and game.turn % 15 == 0:
                board, heads, heading, alive, _ = from_game(game)
                if alive[0] and not nb_isolated(board, heads, alive, 0):
                    out.append((board, heads, heading, alive))
            game.step({r.index: play(game.board.tolist(), (r.row, r.col, r.direction),
                                     [(o.row, o.col, o.direction) for o in game.riders if o.alive and o is not r])
                       for r in game.alive})
        seed += 1
    return out[:count]


def depths(name, cases):
    """(completed depths, seconds) of agents.<name>'s search on every case."""
    module = importlib.import_module(f"agents.{name}.search")
    importlib.import_module(f"agents.{name}.play")          # compiles what play() needs
    search, done = module.search, []

    def counted(state, depth):
        result = search(state, depth)
        done[-1] = depth
        return result

    module.search = counted
    out, secs = [], []
    for board, heads, heading, alive in cases:
        done.append(0)
        start = time.perf_counter()
        module.policy(board, heads, heading, alive, 0, 0.0)
        secs.append(time.perf_counter() - start)
        out.append(done[-1])
    module.search = search
    return out, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=0.75, help="budget per move (mm_paranoid_all.TIME_LIMIT)")
    a = ap.parse_args()
    from agents.mm_paranoid_all import search as minimax
    minimax.TIME_LIMIT = a.seconds
    cases = positions(a.positions)
    print(f"{len(cases)} positions, 128², 8 riders at the start\n")
    print(f"{'agent':<14}{'mean depth':>11}{'median':>8}{'min':>5}{'max':>5}{'max s':>8}")
    for name in AGENTS:
        d, s = depths(name, cases)
        print(f"{name:<14}{np.mean(d):>11.2f}{statistics.median(d):>8}{min(d):>5}{max(d):>5}{max(s):>8.3f}")


if __name__ == "__main__":
    main()
