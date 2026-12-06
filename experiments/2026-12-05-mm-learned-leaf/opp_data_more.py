"""opp_data.py's rows from other games: the other teams' weekly games (the staff's server, 1 s per move, the
archive's weekly/* sources) and run.py's timed games (--keep files). Same columns as opp_data.py, plus each row's
team (the seat's name; "" for run.py games) and source.

    python opp_data_more.py --weekly --test-source weekly/2026-11-21 --out results/opp_staff.npz --every 2
    python opp_data_more.py --games results/opp1_t075.jsonl.gz --out results/opp_t075.npz --every 2

Weekly games: our own seats (--skip, the-gummy-bears) are left out, and the rows of --test-source are the test set
(the week after the training weeks). run.py games: a game in ten (seed % 10 == 0) is held out, as opp_data.py.
Games are rebuilt from their starts (weekly) or seed (run.py) on arrays (tron.standard.rules.step). A rider's row is
kept when it is alive, not sealed off from every other rider (nb_isolated) and the move it played does not crash.
"""

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ["NUMBA_NUM_THREADS"] = "1"

WINDOW = 15


def rows_of(args):
    """(key, rows) of one game given as starts (riders, 3), moves (turns, riders) 0/1/2 and seat names."""
    key, starts, moves, teams, skip, every = args
    from agents.mm_table.opponents import TABLE, move_probs, wall_ahead
    from tron.encoding import DC, DR, TURN
    from tron.optimized.features import CHANNELS, nb_rider_window
    from tron.optimized.fill import nb_isolated
    from tron.standard.rules import step
    n = 128
    R = len(starts)
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(R, np.bool_)
    death = np.zeros(R, np.int64)
    prev = np.zeros(R, np.int64)
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    out = []
    turn = 0
    for mv in moves:
        if alive.sum() <= 1:
            break
        mv = np.asarray(mv, np.int64)
        if turn % every == 0 and turn > 0:
            for i in np.flatnonzero(alive):
                if teams[i] in skip or nb_isolated(board, heads, alive, i):
                    continue
                free = np.array([board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                       (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)])
                if not free[mv[i]]:
                    continue
                nb_rider_window(board, heads, heading, alive, i, win)
                facts = np.array([prev[i], free.sum(), wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]) / 9])
                probs = move_probs(board, heads, heading, prev, i, TABLE)
                out.append((win.ravel().copy(), facts, free, probs, int(mv[i]), turn, int(i), teams[i]))
        for i in np.flatnonzero(alive):
            prev[i] = 0 if mv[i] == 0 else 1
        turn = step(board, heads, heading, alive, death, turn, mv)
    return key, out


def weekly_jobs(skip, every, test_source):
    from tron import archive
    for row in archive.query():
        if not row["source"].startswith("weekly/") or row["size"] != 128:
            continue
        g = archive.load(row["id"])
        yield ((row["source"], row["source"] == test_source), np.asarray(g["starts"]), np.asarray(g["moves"]),
               list(row["seats"]), skip, every)


def run_jobs(paths, every):
    from tron import archive
    from tron.record import DEAD, MOVES
    names = {"forward": 0, "left": 1, "right": 2}
    for p in paths:
        with (gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)) as f:
            for line in f:
                g = json.loads(line)
                R = len(g["names"])
                starts = np.asarray(archive.starts_from_seed(g["seed"], R, 128))
                moves = np.array([[names[MOVES.get(c, c)] if c != DEAD else 0 for c in codes] for codes in g["moves"]])
                yield ((str(p), g["seed"] % 10 == 0), starts, moves, [""] * R, set(), every)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weekly", action="store_true")
    ap.add_argument("--games", nargs="*", default=[])
    ap.add_argument("--test-source", default="weekly/2026-11-21")
    ap.add_argument("--skip", nargs="*", default=["the-gummy-bears"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = list(weekly_jobs(set(a.skip), a.every, a.test_source)) if a.weekly else []
    jobs += list(run_jobs(a.games, a.every))
    t0 = time.time()
    cols = [[] for _ in range(10)]
    with ProcessPoolExecutor(a.workers) as pool:
        for k, ((source, test), rows) in enumerate(pool.map(rows_of, jobs, chunksize=2)):
            for r in rows:
                for c, x in zip(cols, (*r, source, test)):
                    c.append(x)
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} games, {len(cols[0])} rows, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(HERE / a.out, window=np.array(cols[0], np.uint8), facts=np.array(cols[1], np.float32),
                        free=np.array(cols[2], bool), table=np.array(cols[3], np.float32),
                        move=np.array(cols[4], np.int8), turn=np.array(cols[5], np.int32),
                        rider=np.array(cols[6], np.int8), team=np.array(cols[7]), source=np.array(cols[8]),
                        test=np.array(cols[9], bool))
    print(f"{len(jobs)} games, {len(cols[0])} rows ({sum(cols[9])} test) -> {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
