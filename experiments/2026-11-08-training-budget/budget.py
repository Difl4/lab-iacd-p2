"""Training-budget curve: does a cheap search pick the move a strong search picks?

    python budget.py --pick POSITIONS.pkl GAMES_DIR [GAMES_DIR ...] [--positions 300]   # once, on one machine
    python budget.py --search POSITIONS.pkl OUT.jsonl --part K N [--workers 10]          # each machine its share

Contested positions from stored loop games (the rider searched there, not sealed off, another head within 12
cells), spread over the game (alive 15-17 / 10-14 / 5-9 / 2-4 equally). Each is searched exactly as play()
does in self-play (one tree, MCTS_NET, PUCT, opponents from the environment), with the iterations pinned:
reference 50,000 twice (two seeds: the reference's own agreement is the ceiling), then 200 / 800 / 3,200 /
12,800 with 4 seeds each. One JSON line per position: the moves chosen at every budget and seed.
"""

import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BUDGETS = (200, 800, 3200, 12800)
SEEDS = 4
REFERENCE = 50_000
BUCKETS = ((15, 17), (10, 14), (5, 9), (2, 4))
DIRS = ("north", "east", "south", "west")


def positions(games_dirs, n, rng):
    from agents.mcts.train.board import replay
    files = sorted(f for g in games_dirs for f in Path(g).glob("seed_*.npz"))
    per = n // len(BUCKETS)
    picked = {b: [] for b in BUCKETS}
    rng.shuffle(files)
    for f in files:
        if all(len(v) >= per for v in picked.values()):
            break
        with np.load(f) as d:
            moves, iso = d["moves"], d["isolated"]
        seed = int(f.stem.split("_")[1])
        T, R = moves.shape
        want = set(int(t) for t in rng.choice(T, size=min(T, 300), replace=False))
        for turn, board, heads, heading, alive in replay(seed, moves, 128):
            if turn not in want:
                continue
            n_alive = int(alive.sum())
            b = next((b for b in BUCKETS if b[0] <= n_alive <= b[1]), None)
            if b is None or len(picked[b]) >= per:
                continue
            riders = [i for i in np.flatnonzero(alive) if not iso[turn, i]]
            rng.shuffle(riders)
            for i in riders:
                d = np.abs(heads - heads[i])
                d = np.minimum(d, 128 - d).sum(1)
                near = [j for j in np.flatnonzero(alive) if j != i and d[j] <= 12]
                if near:
                    others = [j for j in np.flatnonzero(alive) if j != i]
                    picked[b].append(dict(seed=seed, turn=int(turn), rider=int(i), alive=n_alive,
                                          board=board.copy(), me=(int(heads[i, 0]), int(heads[i, 1]), DIRS[heading[i]]),
                                          opp=[(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others]))
                    break
    return [p for b in BUCKETS for p in picked[b]]


def search_all(p):
    os.environ["MCTS_THREADS"] = "1"
    from agents.mcts import play as P
    out = dict(seed=p["seed"], turn=p["turn"], rider=p["rider"], alive=p["alive"], moves={})
    runs = [(REFERENCE, s) for s in range(2)] + [(b, s) for b in BUDGETS for s in range(SEEDS)]
    for it, s in runs:
        os.environ["MCTS_ITERATIONS"] = str(it)
        P._seed = lambda heads, b, s=s: 7_919 * (s + 1) + int(b.sum())
        P._reuse["tree"] = None
        out["moves"].setdefault(str(it), []).append(P.play(p["board"], p["me"], p["opp"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", nargs="+", metavar=("POSITIONS", "GAMES_DIR"))
    ap.add_argument("--search", nargs=2, metavar=("POSITIONS", "OUT"))
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.pick:
        ps = positions(a.pick[1:], a.positions, np.random.default_rng(0))
        pickle.dump(ps, open(a.pick[0], "wb"))
        print(f"{len(ps)} positions:", {b: sum(b[0] <= p["alive"] <= b[1] for p in ps) for b in BUCKETS}, file=sys.stderr)
        return
    ps = pickle.load(open(a.search[0], "rb"))
    k, n = a.part
    mine = [p for j, p in enumerate(ps) if j % n == k]
    out = Path(a.search[1])
    done = {(r["seed"], r["turn"], r["rider"]) for r in map(json.loads, open(out))} if out.exists() else set()
    todo = [p for p in mine if (p["seed"], p["turn"], p["rider"]) not in done]
    print(f"part {k}/{n}: {len(mine)} positions, {len(todo)} to search", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(out, "a") as f:
        for j, r in enumerate(ex.map(search_all, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{j + 1}/{len(todo)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
