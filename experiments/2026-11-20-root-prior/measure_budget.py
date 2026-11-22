"""The tournament's search budget, measured (21 Nov, Tiago: pinned iterations varied as the tournament's budget varies).
Stored games are replayed; at every STEP-th turn, for SEATS living riders, main's play() searches by its own 1 s clock
with the process's trees (run pinned to 8 cores: the tournament's 8 per player, moves in turn), and the root's visits
per tree are kept with the position's turn, riders alive and filled cells. Moves that do not search (sealed: the
endgame fill) are kept with iterations 0.

    taskset -c 0-7 python measure_budget.py OUT.npz GAME.json ... [--step 25] [--seats 2]
"""
import argparse
import json
import os
import time

import numpy as np

from agents.mcts import play as P
from tron.encoding import from_game
from tron.engine import DIRECTIONS, TronGame
from tron.optimized.rules import nb_step

CODES = {"F": 0, "L": 1, "R": 2}


def protocol(board, heads, heading, alive, i):
    """play()'s arguments for rider i (tron.encoding.from_protocol's inverse)."""
    me = (int(heads[i, 0]), int(heads[i, 1]), DIRECTIONS[int(heading[i])])
    opp = [(int(heads[j, 0]), int(heads[j, 1]), DIRECTIONS[int(heading[j])]) for j in range(len(heads))
           if j != i and alive[j]]
    return board.copy(), me, opp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--seats", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    for g, path in enumerate(a.games):
        d = json.load(open(path))
        moves = np.array([[CODES.get(ch, 0) for ch in row] for row in d["moves"][0]], np.int32)
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=d["size"],
                                                                 seed=d["seeds"][0]))
        for turn in range(len(moves)):
            if turn % a.step == 0 and alive.sum() >= 2:
                for i in rng.choice(np.flatnonzero(alive), min(a.seats, int(alive.sum())), replace=False):
                    before = P._forest.get("trees")
                    mark = None if before is None else int(before[1][:, 0].sum())
                    s = time.perf_counter()
                    P.play(*protocol(board, heads, heading, alive, i))
                    secs = time.perf_counter() - s
                    tr = P._forest["trees"]
                    searched = tr is not before or int(tr[1][:, 0].sum()) != mark
                    per_tree = tr[1][:, 0] if searched else np.zeros(tr[1].shape[0], np.int64)
                    rows.append((g, turn, int(alive.sum()), int(np.count_nonzero(board)), secs,
                                 float(per_tree.mean()), float(per_tree.min()), float(per_tree.max())))
            nb_step(board, heads, heading, alive, death, turn, moves[turn])
        print(f"{g + 1}/{len(a.games)} games, {len(rows)} moves, {time.time() - t0:.0f} s", flush=True)
    r = np.array(rows)
    np.savez(a.out, game=r[:, 0], turn=r[:, 1], alive=r[:, 2], filled=r[:, 3], secs=r[:, 4], iters=r[:, 5],
             iters_min=r[:, 6], iters_max=r[:, 7], trees=P.threads(), cpus=os.process_cpu_count())


if __name__ == "__main__":
    main()
