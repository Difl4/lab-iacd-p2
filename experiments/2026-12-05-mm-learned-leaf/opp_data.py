"""What the other riders do: for an opponent model in mm_brs_fast's search (BRS+, Esser et al.: the opponents that do
not branch play their most likely move instead of the first safe one). One row per rider and sampled turn.

    python opp_data.py results/games_d1.jsonl.gz --out results/opp_d1.npz [--every 10]

Per row, for a living rider not yet sealed off at a turn divisible by --every: its 15x15 window as mm_brs_value's
leaf sees ours (tron.optimized.features.nb_rider_window: trails, the other heads, the cells they can enter next,
turned to face up; 675 cells, uint8), the table's three facts (previous move turned or not, free moves, free cells
straight ahead, agents/mm_table/opponents.py), the moves that do not crash (free), the table's chance of each move,
and the move it played (0 forward, 1 left, 2 right). One game in ten (seed % 10 == 0) is held out.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ["NUMBA_NUM_THREADS"] = "1"

WINDOW = 15


def rows_of_game(args):
    g, every = args
    from agents.mm_table.opponents import TABLE, move_probs, wall_ahead
    from tron.encoding import DC, DR, TURN, from_game
    from tron.engine import TronGame
    from tron.optimized.features import CHANNELS, nb_rider_window
    from tron.record import DEAD, MOVES
    names = {"forward": 0, "left": 1, "right": 2}
    riders = len(g["ranks"])
    sealed = [s if s is not None else 10 ** 9 for s in g["sealed"]]
    game = TronGame(n_riders=riders, size=128, max_turns=2000, seed=g["seed"])
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    prev = np.zeros(riders, np.int64)                   # 1 if the rider's last move was a turn
    out = []
    for turn, codes in enumerate(g["moves"]):
        if game.over:
            break
        played = {i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD}
        if turn % every == 0 and turn > 0:
            board, heads, heading, alive, _ = from_game(game)
            heads = heads.astype(np.int32)
            heading = heading.astype(np.int8)
            n = board.shape[0]
            for i in np.flatnonzero(alive):
                if turn >= sealed[i] or i not in played:
                    continue
                free = np.array([board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                       (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)])
                nb_rider_window(board, heads, heading, alive, i, win)
                facts = np.array([prev[i], free.sum(), wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]) / 9])
                probs = move_probs(board, heads, heading, prev, i, TABLE)
                out.append((win.ravel().copy(), facts, free, probs, names[played[i]], turn, int(i)))
        for i, mv in played.items():
            prev[i] = 0 if mv == "forward" else 1
        game.step(played)
    return g["seed"], out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from dataset import read_games
    t0 = time.time()
    cols = [[] for _ in range(8)]
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (seed, rows) in enumerate(pool.map(rows_of_game, ((g, a.every) for g in read_games(a.games)),
                                                  chunksize=4)):
            for r in rows:
                for c, x in zip(cols, (*r, seed)):
                    c.append(x)
            if k % 200 == 0:
                print(f"{k + 1} games, {len(cols[0])} rows, {time.time() - t0:.0f} s", flush=True)
    seed = np.array(cols[7], np.int64)
    np.savez_compressed(HERE / a.out, window=np.array(cols[0], np.uint8), facts=np.array(cols[1], np.float32),
                        free=np.array(cols[2], bool), table=np.array(cols[3], np.float32),
                        move=np.array(cols[4], np.int8), turn=np.array(cols[5], np.int32),
                        rider=np.array(cols[6], np.int8), seed=seed, test=seed % 10 == 0)
    print(f"{len(seed)} rows -> {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
