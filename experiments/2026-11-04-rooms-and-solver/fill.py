"""A simple fill heuristic on every harvested region, measured against the colour bound.

At each step the rider takes the free neighbour whose remaining region (after taking it) has the
best colour bound; ties go to the neighbour with the fewest free neighbours of its own (hugging the
wall, Warnsdorff's rule). A path that reaches the bound is provably the longest. Adds a "fill" entry
to every region in results/<host>.json and records the paths in results/fills.npz for the report.
The same with a look-ahead of LOOKAHEAD_DEPTH moves (lookahead.py) gives "fill_lookahead".

    python fill.py
"""

import json
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from harvest import N, STEPS, colour_bound, region_of  # noqa: E402
from lookahead import fill_lookahead  # noqa: E402

LOOKAHEAD_DEPTH = 2


def fill(board, head):
    """The path (list of cells, head excluded) the heuristic takes until it has no free neighbour."""
    board = board.copy()
    r, c = head
    path = []
    while True:
        options = []
        for dr, dc in STEPS:
            nr, nc = (r + dr) % N, (c + dc) % N
            if board[nr, nc]:
                continue
            board[nr, nc] = 1
            rest = region_of(board, nr, nc)
            cells = list(zip(*np.nonzero(rest)))
            bound = colour_bound(cells, (nr, nc))[2] if cells else 0
            onward = sum(board[(nr + a) % N, (nc + b) % N] == 0 for a, b in STEPS)
            board[nr, nc] = 0
            options.append((bound, -onward, nr, nc))
        if not options:
            return path
        _, _, r, c = max(options)
        board[r, c] = 1
        path.append((int(r), int(c)))


def main():
    path = HERE / "results" / f"{socket.gethostname()}.json"
    data = json.loads(path.read_text())
    z = np.load(HERE / "results" / "regions.npz")
    fills = np.zeros((len(data["regions"]), 4000, 2), np.int16) - 1
    ahead = fills.copy()
    for k, rec in enumerate(data["regions"]):
        p = fill(z["boards"][rec["index"]], tuple(rec["head"]))
        rec["fill"] = len(p)
        fills[k, :len(p)] = p
        q = fill_lookahead(z["boards"][rec["index"]], tuple(rec["head"]), LOOKAHEAD_DEPTH)
        rec["fill_lookahead"] = len(q)
        ahead[k, :len(q)] = q
    np.savez_compressed(HERE / "results" / "fills.npz", paths=fills, lookahead=ahead)
    path.write_text(json.dumps(data, indent=1))
    r = data["regions"]
    at_bound = sum(x["fill"] >= x["bound"] for x in r)
    ratio = np.array([x["fill"] / x["bound"] for x in r if x["bound"] > 0])
    print(f"{len(r)} regions: the heuristic reaches the colour bound (provably optimal) in {at_bound}")
    print(f"fill / bound: median {np.median(ratio):.3f}, p10 {np.percentile(ratio, 10):.3f}, min {ratio.min():.3f}")
    for lo, hi in ((1, 80), (81, 500), (501, 2000), (2001, 20000)):
        s = [x for x in r if lo <= x["size"] <= hi and x["bound"] > 0]
        if s:
            q = np.array([x["fill"] / x["bound"] for x in s])
            lost = sum(x["bound"] - x["fill"] for x in s)
            print(f"  size {lo:5d}-{hi:5d}: {len(s):3d} regions, at bound {sum(x['fill'] >= x['bound'] for x in s):3d}, "
                  f"fill/bound median {np.median(q):.3f} min {q.min():.3f}, cells short of the bound in total {lost}")
    at_bound2 = sum(x["fill_lookahead"] >= x["bound"] for x in r)
    print(f"with a look-ahead of {LOOKAHEAD_DEPTH} moves: at the bound in {at_bound2}; "
          f"fill/bound min {min(x['fill_lookahead'] / x['bound'] for x in r if x['bound'] > 0):.3f}; cells short of the bound "
          f"in total {sum(x['bound'] - x['fill_lookahead'] for x in r)} (simple: {sum(x['bound'] - x['fill'] for x in r)})")
    worse = [x for x in r if x["fill_lookahead"] < x["fill"]]
    print(f"regions where the look-ahead does worse than the simple fill: {len(worse)}", [(x['size'], x['fill'], x['fill_lookahead']) for x in worse])
    small = [x for x in r if "longest" in x]
    print(f"small regions: heuristic equals the exhaustive search in {sum(x['fill'] == x['longest'] for x in small)}/{len(small)}, "
          f"beats it (search ran out of budget) in {sum(x['fill'] > x['longest'] for x in small)}")


if __name__ == "__main__":
    main()
