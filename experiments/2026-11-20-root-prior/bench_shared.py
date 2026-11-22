"""Throughput of the shared tree against the forest (21 Nov, Tiago: can the 7% be cut?): stored-game positions, each
searched at a fixed budget per tree by FOREST (TREES trees) and SHARED (one tree, TREES workers), alternating, on the
code under PYTHONPATH (this tree: in-flight visits; the merge tree: the separate in-flight array). Kept: wall seconds
of each; reported: the median ratio SHARED / FOREST. Run it on free physical cores (taskset), one at a time.

    taskset -c <8 cpus> python bench_shared.py GAME.json ... [--iters 4000 --trees 8 --step 50 --reps 3]
"""
import argparse
import inspect
import json
import time

import numpy as np

from agents.mcts import play as P
from agents.mcts.optimized import nb_forest_search_net, nb_shared_search_net, tree_seed
from measure_merge import CODES
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.rules import nb_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    T = a.trees
    old = "vloss" in inspect.signature(nb_shared_search_net.py_func).parameters
    with_net, table, options = P.net("MCTS_NET"), P.straight("MCTS_NET"), P.knobs(P.seat_of("MCTS_NET"))
    forest = P.new_forest(T, P.CAPACITY, 0)
    shared = P.new_forest(1, T * P.CAPACITY, 0)
    view = tuple(x[0] for x in shared)
    vl = (np.zeros(T * P.CAPACITY, np.int64),) if old else ()
    ratios = []
    for g, path in enumerate(a.games):
        d = json.load(open(path))
        moves = np.array([[CODES.get(ch, 0) for ch in row] for row in d["moves"][0]], np.int32)
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=d["size"],
                                                                 seed=d["seeds"][0]))
        prev = np.zeros(len(heads), np.int32)
        for turn in range(len(moves)):
            if turn % a.step == 0 and alive.sum() >= 2:
                i = int(np.flatnonzero(alive)[0])
                order = [i] + [j for j in range(len(heads)) if j != i]
                b, hd, hg, al, pv = board.copy(), heads[order].copy(), heading[order].copy(), alive[order].copy(), \
                    prev[order].copy()
                if P.endgame_move(b, hd, hg, al, 0) < 0:
                    extra = dict(straight=table, prev=pv) if table is not None else {}
                    for r in range(a.reps):
                        seed = 7919 * turn + 104729 * g + r
                        P.clear_forest(forest, seed)
                        s = time.perf_counter()
                        nb_forest_search_net(forest, b, hd, hg, al, 0, a.iters, *with_net, **options, **extra)
                        f = time.perf_counter() - s
                        P.clear_forest(shared, seed)
                        rngs = np.array([[tree_seed(seed, w)] for w in range(T)], np.uint64)
                        s = time.perf_counter()
                        nb_shared_search_net(view, rngs, *vl, b, hd, hg, al, 0, a.iters, *with_net, **options, **extra)
                        ratios.append((time.perf_counter() - s) / f)
            prev = (moves[turn] != 0).astype(np.int32)
            nb_step(board, heads, heading, alive, death, turn, moves[turn])
    r = np.array(ratios)
    print(f"{'old (separate in-flight array)' if old else 'new (in-flight visits)'}: {len(r)} searches, "
          f"SHARED / FOREST median {np.median(r):.3f} (p10 {np.percentile(r, 10):.3f}, p90 {np.percentile(r, 90):.3f})")


if __name__ == "__main__":
    main()
