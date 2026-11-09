"""Self-seals in stored games: a rider whose OWN move cuts its region off from every living opponent head.

    python selfseal_scan.py OUT.jsonl --games DIR... [--workers N] [--limit N]

With seal turn s (first state where rider i is isolated, proof.states), the seal is the rider's own when, at state
s-1, the region touched a living opponent head, and with only i's move applied (everyone else unmoved) it no longer
does. Other seals: an opponent plugged the gap, an adjacent opponent died or moved on. Per own seal: the region at s,
the riders alive at s, and "lost": some rider alive at s finished ahead of i (stored final_ranks). Every
stored seal of every rider is written, own or not, with its kind. For an own seal, each other legal move at s-1
(everyone else unmoved): the region it enters and whether that one is sealed too ("alts").
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from proof import states  # noqa: E402

N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)                  # north, east, south, west (tron.encoding)


def touches(region, heads, alive, me):
    n = region.shape[0]
    return [j for j in range(len(alive)) if j != me and alive[j]
            and any(region[(int(heads[j, 0]) + dr) % n, (int(heads[j, 1]) + dc) % n] for dr, dc in N4)]


def scan(path):
    from tron.optimized.fill import nb_region
    with np.load(path) as d:
        mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
        final = d["final_ranks"].copy()
        seed = int(Path(path).stem.split("_")[1])
    snaps, sealed = states({"players": ["loop"] * 17, "size": 128, "seed": seed, "moves": mv})
    last = len(snaps) - 1
    death = {}
    for t in range(1, len(snaps)):
        for j in np.flatnonzero(snaps[t - 1][3] & ~snaps[t][3]):
            death[int(j)] = t
    rows = []
    for i, (s, cells) in sealed.items():
        if s < 1:
            continue
        board, heads, heading, alive = snaps[s - 1]
        _, heads2, _, alive2 = snaps[s]
        before = nb_region(board, int(heads[i, 0]), int(heads[i, 1]))
        near = touches(before, heads, alive, i)
        b1 = board.copy()
        b1[int(heads2[i, 0]), int(heads2[i, 1])] = 1
        mine = nb_region(b1, int(heads2[i, 0]), int(heads2[i, 1]))
        own = bool(near) and alive2[i] and not touches(mine, heads, alive, i)
        kind = "own" if own else ("opponent died" if any(not alive2[j] for j in near) else "opponent" if near else "other")
        alts = []                                   # the other moves at s-1, everyone else unmoved
        if own:
            n = board.shape[0]
            for m in range(3):
                if m == "FLR".index(mv[s - 1][i]):
                    continue
                h = (int(heading[i]) + (0, -1, 1)[m]) % 4
                r, c = (int(heads[i, 0]) + DR[h]) % n, (int(heads[i, 1]) + DC[h]) % n
                if board[r, c]:
                    continue
                b2 = board.copy()
                b2[r, c] = 1
                reg = nb_region(b2, r, c)
                alts.append({"move": "FLR"[m], "region": int(reg.sum()), "sealed": not touches(reg, heads, alive, i)})
        others = [j for j in np.flatnonzero(alive2) if j != i]
        di = death.get(i, last + 1)
        outlived_by = sum(final[j] < final[i] for j in others)
        rows.append({"seed": seed, "rider": i, "seal": s, "region": cells, "alive": int(alive2.sum()), "kind": kind,
                     "death": di, "survived_after": di - s, "final_rank": float(final[i]), "outlived_by": int(outlived_by), "lost": bool(outlived_by > 0), "alts": alts})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted({p.name: p for d in a.games for p in Path(d).glob("seed_*.npz")}.values())
    files = files[:a.limit] if a.limit else files
    with open(a.out, "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(scan, map(str, files)):
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"{len(files)} games scanned", file=sys.stderr)


if __name__ == "__main__":
    main()
