"""run.py's games with no clock: both search exactly --depth rounds, so only the evaluation differs.

    caffeinate -i python experiments/2026-12-02-mm-chambers/fixed_depth.py --depth 1 --games 40
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from run import AGENTS


def game(args):
    seed, depth = args
    from agents.mm_paranoid_all import search as minimax
    from tron.evaluate import load, play_recorded
    minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, depth
    names = [AGENTS[(i + seed) % 2] for i in range(8)]
    seats, _ = play_recorded([load(f"agents.{a}.play:play") for a in names], 128, 2000, seed, 1e9, stop_sealed=True)
    return [float(np.mean([s["rank"] for s, n in zip(seats, names) if n == a])) for a in AGENTS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--first-seed", type=int, default=6_200_000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        ranks = np.array(list(pool.map(game, [(a.first_seed + i, a.depth) for i in range(a.games)])))
    diff = ranks[:, 1] - ranks[:, 0]
    boot = diff[np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
    print(json.dumps({"depth": a.depth, "games": a.games, "chambers": ranks[:, 0].mean(), "fast": ranks[:, 1].mean(),
                      "difference": diff.mean(), "ci": list(np.percentile(boot, [2.5, 97.5])),
                      "ahead": int((diff > 0).sum()), "behind": int((diff < 0).sum())}))
