"""Ownership-forecast data for the root CNN, from every archived 128² 17-rider game without obstacles: one npz per
game in the territory forecast's format (`../2026-11-08-territory-forecast/p1data.py`), built from the archive's own
starts and moves instead of a seed.

    python build.py OUT_DIR [--workers 12]

The split key (`seed` in each file, read by p1train.load: % 10 == 0 test, == 1 validation) is a hash of the game id,
except that the games the hard-case gates use are forced into the test split: the mistake finder's robust escapes
(loop gens 1-2) and the window-size reference positions (leaf-value/run1). The game's real seed is kept as
`game_seed`.
"""

import argparse
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE.parent / "2026-11-08-board-variants")]


def hard_case_games():
    from tron import archive
    rows = archive.index()
    ids = {r["id"] for r in rows if r["source"] == "leaf-value/run1"}
    for f in ("robust_gen1.jsonl.gz", "robust_gen2.jsonl.gz"):
        for e in map(json.loads, gzip.open(HERE.parent / "2026-11-08-mistake-finder" / "results" / f, "rt")):
            src = "loop/gen_001" if e["seed"] < 2_000_000 else "loop/gen_002"
            ids |= {r["id"] for r in rows if r["source"] == src and r.get("seed") == e["seed"]}
    return ids


def split_key(gid, forced):
    """A number whose last digit is the split p1train.load reads: 0 test (and every forced game), 1 validation, 2-9
    training; the digit comes from the game id, so a game's split never changes."""
    digit = 0 if gid in forced else int(gid[12:16], 16) % 10
    return int(gid[:12], 16) * 10 + digit


def build(args):
    gid, out, forced = args
    from leafbench import voronoi
    from tron import archive
    from tron.optimized.rules import nb_ranks, nb_step
    path = Path(out) / f"{gid}.npz"
    if path.exists():
        return gid, "kept"
    g = archive.load(gid)
    if g["obstacles"] is not None:
        return gid, "obstacles"
    n, moves = g["size"], np.asarray(g["moves"], np.int32)
    T, R = moves.shape
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(g["starts"][:, :2], np.int32)
    heading = np.ascontiguousarray(g["starts"][:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(R, np.bool_)
    death = np.full(R, -1, np.int32)
    laid = np.full((n, n), -1, np.int16)
    who = np.full((n, n), -1, np.int8)
    for i in range(R):
        laid[heads[i, 0], heads[i, 1]] = 0
        who[heads[i, 0], heads[i, 1]] = i
    H = np.zeros((T + 1, R, 2), np.int16)
    D = np.zeros((T + 1, R), np.int8)
    A = np.zeros((T + 1, R), np.bool_)
    vor = []
    turn = 0
    for t in range(T + 1):
        H[t], D[t], A[t] = heads, heading, alive
        if t % 10 == 0:
            vor.append(voronoi(board, heads, alive)[0].astype(np.int8))
        if t == T or alive.sum() <= 1:
            H[t + 1:], D[t + 1:], A[t + 1:] = heads, heading, alive
            if t < T:
                vor.extend([vor[-1]] * (T // 10 + 1 - len(vor)))
            break
        was = alive.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, moves[t])
        for i in range(R):
            if was[i] and laid[heads[i, 0], heads[i, 1]] < 0:
                laid[heads[i, 0], heads[i, 1]] = turn
                who[heads[i, 0], heads[i, 1]] = i
    ranks = nb_ranks(alive, death)
    key = split_key(gid, forced)
    np.savez_compressed(path, final=np.asarray(g["ranks"], float), source=g["source"], seed=key,
                        game_seed=g.get("seed", -1), game=gid, agents=np.array([]), vor=np.stack(vor), laid=laid,
                        who=who, heads=H, heading=D, alive=A, ranks_check=ranks)
    return gid, "built" if np.allclose(ranks, g["ranks"]) else "built, ranks differ"


def main():
    from tron import archive
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    forced = hard_case_games()
    rows = [r for r in archive.index() if r["size"] == 128 and r["riders"] == 17 and r.get("layout") in (None, "none")]
    rows = rows[: a.limit] if a.limit else rows
    jobs = [(r["id"], a.out, forced) for r in rows]
    counts = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (gid, what) in enumerate(pool.map(build, jobs, chunksize=4)):
            counts[what] = counts.get(what, 0) + 1
            if k % 100 == 0:
                print(f"{k + 1}/{len(jobs)} {counts}", flush=True)
    print(f"{len(jobs)} games: {counts}; forced into test: {len(forced)}")


if __name__ == "__main__":
    main()
