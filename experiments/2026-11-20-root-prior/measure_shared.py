"""The shared tree against main's forest (21 Nov, Tiago: one tree searched by every core, deeper). Positions from
stored games; each gets the tournament budget per tree N (MCTS_BUDGET_MODEL) and is searched three ways with main's
settings: FOREST (main: TREES trees of N, in parallel), SHARED (one tree, TREES workers of N each, in parallel) and
SINGLE (one tree of TREES x N on one core: the depth a shared tree aims at). Kept: depths (measure_merge.depths), the
move, whether it is SINGLE's, the wall time of FOREST and SHARED (same N per core: their ratio is the throughput cost
of sharing) and whether SHARED's root holds every iteration.

    taskset -c <8 cpus> python measure_shared.py OUT.npz GAME.json ... [--step 50] [--trees 8]
"""
import argparse
import json
import time

import numpy as np

from agents.mcts import play as P
from agents.mcts.optimized import nb_forest_search_net, nb_shared_search_net, tree_seed
from measure_merge import CODES, depths
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.rules import nb_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--trees", type=int, default=8)
    a = ap.parse_args()
    with_net, table, options = P.net("MCTS_NET"), P.straight("MCTS_NET"), P.knobs(P.seat_of("MCTS_NET"))
    T = a.trees
    forest = P.new_forest(T, P.CAPACITY, 0)
    shared = P.new_forest(1, T * P.CAPACITY, 0)
    single = P.new_forest(1, T * P.CAPACITY, 0)
    rows = []
    t0 = time.time()
    for g, path in enumerate(a.games):
        d = json.load(open(path))
        moves = np.array([[CODES.get(ch, 0) for ch in row] for row in d["moves"][0]], np.int32)
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=d["size"],
                                                                 seed=d["seeds"][0]))
        prev = np.zeros(len(heads), np.int32)
        for turn in range(len(moves)):
            if turn % a.step == 0 and alive.sum() >= 2:
                i = int(np.flatnonzero(alive)[turn // a.step % int(alive.sum())])
                order = [i] + [j for j in range(len(heads)) if j != i]
                b, hd, hg, al, pv = board.copy(), heads[order].copy(), heading[order].copy(), alive[order].copy(), \
                    prev[order].copy()
                if P.endgame_move(b, hd, hg, al, 0) < 0:
                    n = P.budget_draw(b, hd, None, al)
                    seed = 7919 * turn + 104729 * g
                    extra = dict(straight=table, prev=pv) if table is not None else {}
                    P.clear_forest(forest, seed)
                    s = time.perf_counter()
                    nb_forest_search_net(forest, b, hd, hg, al, 0, n, *with_net, **options, **extra)
                    forest_s = time.perf_counter() - s
                    P.clear_forest(shared, seed)
                    rngs = np.array([[tree_seed(seed, w)] for w in range(T)], np.uint64)
                    view = tuple(x[0] for x in shared)
                    s = time.perf_counter()
                    nb_shared_search_net(view, rngs, b, hd, hg, al, 0, n, *with_net, **options, **extra)
                    shared_s = time.perf_counter() - s
                    P.clear_forest(single, seed)
                    nb_forest_search_net(single, b, hd, hg, al, 0, T * n, *with_net, **options, **extra)
                    best = max(range(T), key=lambda t: depths(forest, t)[0])
                    rows.append([g, turn, int(alive.sum()), n, forest_s, shared_s,
                                 int(shared[1][0, 0]) == T * n,
                                 int(P.best_move(single)), int(P.best_move(forest)), int(P.best_move(shared)),
                                 *depths(single, 0), *depths(forest, best), *depths(shared, 0)])
            prev = (moves[turn] != 0).astype(np.int32)
            nb_step(board, heads, heading, alive, death, turn, moves[turn])
        print(f"{g + 1}/{len(a.games)} games, {len(rows)} positions, {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, rows=np.array(rows, float), trees=T, columns=np.array(
        ["game", "turn", "alive", "iters", "forest_s", "shared_s", "shared_exact", "single_move", "forest_move",
         "shared_move"] + [f"{w}_{m}" for w in ("single", "forest", "shared") for m in ("line", "deepest", "mean")]))


if __name__ == "__main__":
    main()
