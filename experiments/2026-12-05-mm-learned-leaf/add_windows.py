"""Add the rider's 15x15 window to dataset.py and pairs.py files, by replaying their games (no search is redone).

    python add_windows.py data results/data_d1.npz results/games_d1.jsonl.gz --out results/data_d1_w.npz [--n 600]
    python add_windows.py pairs results/pairs_d2.npz results/games_d1.jsonl.gz --out results/pairs_d2_w.npz

The window is mm_brs_value's leaf_window, the very function a window net's leaf calls: trails, the other living heads
and the cells they can enter next, turned to face up, flattened (CHANNELS * 15 * 15, 0/1, uint8). A data file gets
"window" per position; a pairs file "windows" per position and move, the child pairs.py built (our move, every
opponent's first safe move), zero where the move is not valid. Only the rows of the first --n games of the file are
kept (all of them by default), in the file's order.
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


def windows_of_game(args):
    kind, g, wanted, every = args
    from dataset import positions
    from agents.mm_brs_value.search import WINDOW, leaf_window
    from agents.mm_paranoid.search import first_safe_move
    from tron.optimized.features import CHANNELS
    from tron.optimized.rules import nb_step
    size = CHANNELS * WINDOW * WINDOW
    out = {}
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    for turn, me, board, heads, heading, alive in positions(g, every):
        if (turn, me) not in wanted:
            continue
        heads = heads.astype(np.int32)
        heading = heading.astype(np.int8)
        if kind == "data":
            leaf_window(board, heads, heading, alive, me, win)
            out[(turn, me)] = win.ravel().copy()
            continue
        rows = np.zeros((3, size), np.uint8)
        safe = [first_safe_move(board, heads, heading, i) for i in range(len(alive))]
        for m in range(3):
            b, hd, hg, al = board.copy(), heads.copy(), heading.copy(), alive.copy()
            moves = np.array([m if i == me else safe[i] for i in range(len(alive))], np.int64)
            nb_step(b, hd, hg, al, np.full(len(al), -1, np.int32), turn, moves)
            if al[me]:
                leaf_window(b, hd, hg, al, me, win)
                rows[m] = win.ravel()
        out[(turn, me)] = rows
    return g["seed"], out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("data", "pairs"))
    ap.add_argument("file")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = dict(np.load(a.file))
    from dataset import read_games
    order = list(dict.fromkeys(d["seed"].tolist()))
    chosen = set(order[: a.n] if a.n else order)
    keep = np.isin(d["seed"], list(chosen))
    d = {k: (v[keep] if v.ndim and len(v) == len(keep) else v) for k, v in d.items()}
    wanted = {}
    for s, t, r in zip(d["seed"], d["turn"], d["rider"]):
        wanted.setdefault(int(s), set()).add((int(t), int(r)))
    jobs = [(a.kind, g, wanted[g["seed"]], a.every) for g in read_games(a.games) if g["seed"] in chosen]
    found = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (seed, rows) in enumerate(pool.map(windows_of_game, jobs)):
            found[seed] = rows
            if k % 100 == 0:
                print(f"{k + 1}/{len(jobs)} games, {time.time() - t0:.0f} s", flush=True)
    win = np.stack([found[int(s)][(int(t), int(r))] for s, t, r in zip(d["seed"], d["turn"], d["rider"])])
    d["window" if a.kind == "data" else "windows"] = win
    np.savez_compressed(a.out, **d)
    print(f"{len(win)} rows, {len(jobs)} games -> {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
