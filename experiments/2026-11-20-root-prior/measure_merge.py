"""Merged trees vs root parallelism (21 Nov, Tiago: checkpoints that merge the trees give deeper searches; a merge per
iteration is one tree with every core's iterations). Positions from stored games; each gets the tournament budget per
tree (the budget model's draw, MCTS_BUDGET_MODEL) and is searched by main's settings with TREES trees in K parts
merged after each (K = 1: root parallelism, main today), and by ONE tree with TREES x the iterations (the depth
limit). Kept per position and K: the most-visited line's length (our moves), the deepest node, the visit-weighted
node depth, the merge time and the search time, the move and whether it is the single tree's.

    taskset -c ... python measure_merge.py OUT.npz GAME.json ... [--ks 1 2 4 8 16 32 64] [--step 50] [--trees 8]
"""
import argparse
import json
import os
import time

import numpy as np

from agents.mcts import play as P
from agents.mcts.optimized import merge_scratch, nb_merge_forest
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.rules import nb_step

CODES = {"F": 0, "L": 1, "R": 2}


def depths(tree, t):
    """(principal line length, deepest node, visit-weighted mean depth) of tree t."""
    child, visits = tree[0][t], tree[1][t]
    stack, deepest, weighted, total = [(0, 0)], 0, 0.0, 0
    while stack:
        node, d = stack.pop()
        deepest = max(deepest, d)
        weighted += d * visits[node]
        total += visits[node]
        for a in range(3):
            if child[node, a] >= 0:
                stack.append((int(child[node, a]), d + 1))
    line, node = 0, 0
    while True:
        kids = [int(child[node, a]) for a in range(3) if child[node, a] >= 0]
        if not kids:
            break
        node = max(kids, key=lambda c: visits[c])
        line += 1
    return line, deepest, weighted / max(total, 1)


def run(pos, iters, trees, parts, seed, with_net, table, scaled=False):
    b, heads, heading, alive, prev = pos
    forest = P.new_forest(trees, P.CAPACITY, seed)
    scratch = merge_scratch(P.CAPACITY) if parts > 1 else None
    search_s = merge_s = 0.0
    for k in range(parts):
        s = time.perf_counter()
        P._search(forest, b, heads, heading, alive, iters * (k + 1) // parts - iters * k // parts, with_net, None,
                  table, prev if table is not None else None, options=P.knobs(P.seat_of("MCTS_NET")))
        search_s += time.perf_counter() - s
        if scratch is not None:
            s = time.perf_counter()
            nb_merge_forest(forest, *scratch, scaled)
            merge_s += time.perf_counter() - s
    return forest, int(P.best_move(forest)), search_s, merge_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--scaled", action="store_true", help="each tree continues from its share of the merge")
    a = ap.parse_args()
    with_net, table = P.net("MCTS_NET"), P.straight("MCTS_NET")
    warm = P.new_forest(2, P.CAPACITY, 0)                                 # compile the merge before timing it
    nb_merge_forest(warm, *merge_scratch(P.CAPACITY), a.scaled)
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
                sub = (board.copy(), heads[order].copy(), heading[order].copy(), alive[order].copy(), prev[order].copy())
                if P.endgame_move(*sub[:4], 0) < 0:                   # a searched move (not the sealed fill)
                    iters = P.budget_draw(sub[0], sub[1], None, sub[3])
                    seed = 7919 * turn + 104729 * g
                    one, one_move, one_s, _ = run(sub, iters * a.trees, 1, 1, seed, with_net, table)
                    row = [g, turn, int(alive.sum()), iters, one_move, one_s, *depths(one, 0)]
                    for k in a.ks:
                        f, m, ss, ms = run(sub, iters, a.trees, k, seed, with_net, table, a.scaled)
                        best = max(range(a.trees), key=lambda t: depths(f, t)[0])   # merged: all trees alike
                        row += [m, ss, ms, *depths(f, best)]
                    rows.append(row)
            prev = (moves[turn] != 0).astype(np.int32)
            nb_step(board, heads, heading, alive, death, turn, moves[turn])
        print(f"{g + 1}/{len(a.games)} games, {len(rows)} positions, {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, rows=np.array(rows, float), ks=np.array(a.ks), trees=a.trees,
             columns=np.array(["game", "turn", "alive", "iters", "one_move", "one_s", "one_line", "one_deepest",
                               "one_mean"] + [f"k{k}_{c}" for k in a.ks for c in
                                              ("move", "search_s", "merge_s", "line", "deepest", "mean")]),
             model=os.environ.get("MCTS_BUDGET_MODEL", ""), scaled=a.scaled)


if __name__ == "__main__":
    main()
