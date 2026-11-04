"""Realistic query sets: snapshots of seeded 14-rider games, and the space/territory calls an agent makes.

Riders: 10 greedy_space + 4 safe_random (compiled twins, stepped by nb_step). At each snapshot turn,
every living rider's free candidate cells are queried exactly as greedy_space does: the cell is
marked, the head moved there, then space(board, r, c) and territory(board, heads, alive).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.greedy_space.optimized import nb_policy as greedy
from agents.safe_random.optimized import nb_policy as rnd
from tron.encoding import DC, DR, TURN, heading_index
from tron.engine import start_positions
from tron.optimized.rules import nb_step

SNAPS = (10, 100, 300, 600, 1000, 1500)
R, N = 14, 128


def game(seed):
    rng = np.random.default_rng(seed)
    board = np.zeros((N, N), np.uint8)
    heads = np.zeros((R, 2), np.int32)
    heading = np.zeros(R, np.int8)
    for i, (r, c, d) in enumerate(start_positions(R, N, rng)):
        heads[i] = r, c
        heading[i] = heading_index(d)
        board[r, c] = 1
    alive = np.ones(R, np.bool_)
    death = np.full(R, -1, np.int32)
    pol = [greedy] * 10 + [rnd] * 4
    turn = 0
    out = []
    while alive.sum() > 1 and turn < 2000:
        if turn in SNAPS:
            out.append((turn, board.copy(), heads.copy(), heading.copy(), alive.copy()))
        moves = np.array([pol[i](board, heads, heading, alive, i, rng.random()) if alive[i] else 0
                          for i in range(R)], np.int64)
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    return out


def queries(snap):
    turn, board, heads, heading, alive = snap
    qs = []
    for me in range(R):
        if not alive[me]:
            continue
        for move in range(3):
            h = (heading[me] + TURN[move]) % 4
            r, c = (heads[me, 0] + DR[h]) % N, (heads[me, 1] + DC[h]) % N
            if board[r, c]:
                continue
            b = board.copy()
            b[r, c] = 1
            hd = heads.copy()
            hd[me] = r, c
            qs.append((b, int(r), int(c), hd, alive.copy(), me))
    return qs


if __name__ == "__main__":
    data = {t: [] for t in SNAPS}
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    for seed in range(games):
        for snap in game(seed):
            data[snap[0]].extend(queries(snap))
    arrays = {}
    for t, qs in data.items():
        if not qs:
            continue
        arrays[f"b{t}"] = np.stack([q[0] for q in qs])
        arrays[f"rc{t}"] = np.array([(q[1], q[2], q[5]) for q in qs], np.int32)
        arrays[f"h{t}"] = np.stack([q[3] for q in qs])
        arrays[f"a{t}"] = np.stack([q[4] for q in qs])
        print(t, len(qs), "queries, mean board fill", f"{arrays[f'b{t}'].mean():.3f}")
    np.savez_compressed(Path(__file__).parent / "results" / "queries.npz", **arrays)
