"""How often can `space` be updated as S - 1 instead of recounted? Writes results/<host>.json.

For every cell taken in 10 seeded 14-rider games (10 greedy_space + 4 safe_random, as in
experiments/2026-11-04-bitboards), the local check looks at the 8 cells around it on the board
before it was taken, with the cells taken earlier in the same turn already applied (up to 14 cells
change per turn, and two taken side by side can split a region that neither splits alone): if its free edge neighbours form at most one group connected around the ring,
taking the cell cannot split a region, so every region it touched just loses one cell. Two or more
groups: the region may have split, and a flood fill is needed. The check never gives a wrong answer;
a false alarm only costs an unneeded recount, so the recount rate below is an upper bound. Every
10th "cannot split" verdict is audited with a flood fill on the board after the move.

    python split_rate.py [games]
"""

import json
import platform
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from agents.greedy_space.optimized import nb_policy as greedy  # noqa: E402
from agents.safe_random.optimized import nb_policy as rnd  # noqa: E402
from tron.encoding import heading_index  # noqa: E402
from tron.engine import start_positions  # noqa: E402
from tron.optimized._jit import njit  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

R, N = 14, 128
RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]   # clockwise; even k = edge
PHASES = ((1, 99), (100, 299), (300, 999), (1000, 2000))


def free_groups(board, r, c):
    """Groups of free cells around (r, c), connected along the ring, that contain an edge neighbour."""
    free = [board[(r + dr) % N, (c + dc) % N] == 0 for dr, dc in RING]
    if all(free):
        return 1
    start = free.index(False)
    groups, has_edge = 0, False
    for i in range(1, 9):
        k = (start + i) % 8
        if free[k]:
            has_edge |= k % 2 == 0
        else:
            groups += has_edge
            has_edge = False
    return groups


@njit
def reached(board, r, c):
    """Free cells connected to (r, c) (a 0/1 mask), by BFS."""
    n = board.shape[0]
    seen = np.zeros((n, n), np.uint8)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    seen[r, c] = 1
    qr[0], qc[0] = r, c
    head, tail = 0, 1
    while head < tail:
        cr, cc = qr[head], qc[head]
        head += 1
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = (cr + dr) % n, (cc + dc) % n
            if not seen[nr, nc] and board[nr, nc] == 0:
                seen[nr, nc] = 1
                qr[tail], qc[tail] = nr, nc
                tail += 1
    return seen


def still_connected(after, r, c):
    """Ground truth for a 'cannot split' verdict: the free edge neighbours of (r, c) still reach each other."""
    free = [((r + dr) % N, (c + dc) % N) for dr, dc in RING[::2] if after[(r + dr) % N, (c + dc) % N] == 0]
    if len(free) < 2:
        return True
    mask = reached(after, *free[0])
    return all(mask[cell] for cell in free[1:])


def game(seed, counts, audit):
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
    policies = [greedy] * 10 + [rnd] * 4
    turn = 0
    while alive.sum() > 1 and turn < 2000:
        moves = np.array([policies[i](board, heads, heading, alive, i, rng.random()) if alive[i] else 0
                          for i in range(R)], np.int64)
        before = board.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
        phase = next(p for p in PHASES if p[0] <= turn <= p[1])
        work = before                                # this turn's cells, applied one at a time
        for r, c in zip(*np.nonzero(board & ~before)):
            split = free_groups(work, r, c) >= 2
            work = work.copy()
            work[r, c] = 1
            counts[phase][0] += 1
            counts[phase][1] += split
            if not split and counts[phase][0] % 10 == 0:          # audit every 10th 'cannot split'
                audit[0] += 1
                audit[1] += not still_connected(work, r, c)


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    counts = {p: [0, 0] for p in PHASES}
    audit = [0, 0]                                   # 'cannot split' verdicts checked, and found wrong
    for seed in range(games):
        game(seed, counts, audit)
    rows = []
    for (lo, hi), (taken, recount) in [*counts.items(), ((1, 2000), [sum(v[i] for v in counts.values()) for i in (0, 1)])]:
        rows.append({"turns": [lo, hi], "cells_taken": taken, "recounts": recount,
                     "recount_share": recount / max(taken, 1)})
        print(f"turns {lo:4d}-{hi:4d}: {taken:6d} cells taken, {100 * recount / max(taken, 1):4.1f}% need a recount")
    print(f"audit: {audit[0]} 'cannot split' verdicts checked by flood fill, {audit[1]} wrong")
    sh = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()  # noqa: E731
    out = HERE / "results" / f"{socket.gethostname()}.json"
    out.write_text(json.dumps({"games": games, "python": platform.python_version(), "numpy": np.__version__,
                               "commit": sh("git", "rev-parse", "HEAD"), "dirty": bool(sh("git", "status", "--porcelain")),
                               "rows": rows,
                               "audit": {"checked": audit[0], "wrong": audit[1]}}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
