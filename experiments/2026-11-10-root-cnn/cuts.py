"""Realised cuts: every time the free space splits in a stored game, what closed it and how it looked beforehand.

A split is a turn at which one connected piece of free cells (joined by sides, on the torus) becomes two or more.
Nothing about rooms or doors is assumed: the game says where a barrier was completed. For each split:

- the pieces and their sizes; `severed` = every cell outside the largest piece;
- the barrier: filled cells with two of the pieces among their 8 neighbours, each with its age (turns since it was
  laid) and the rider that laid it. Seen from k turns earlier, the cells of the barrier that were still free are
  the cut that was about to be drawn (`fresh`), and the riders that drew it;
- the width k turns earlier: the fewest cells whose filling would have separated the two largest pieces then
  (vertex-disjoint routes between them, by maximum flow) — what a detector counting cells would have named;
- the riders: inside a small piece, or touching several pieces and which one they then entered.

    python cuts.py GAMES_DIR OUT.jsonl.gz [--workers 4] [--limit N]     # one row per split
    python cuts.py --report OUT.jsonl.gz                                 # the tables
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

DR = np.array([-1, 0, 1, 0], np.int64)
DC = np.array([0, 1, 0, -1], np.int64)
KS = (1, 10, 30, 100)
MIN_WIDTH_SEVERED = 20        # the width is computed for splits severing at least this many cells
BIG = 1_000_000
WIDTH_CAP = 64                # widths are counted up to this many cells


@njit(cache=True)
def components(free):
    """Free cells joined by sides on the torus -> (id per cell, -1 where filled; size per id)."""
    n = free.shape[0]
    comp = np.full((n, n), -1, np.int32)
    sizes = np.zeros(n * n, np.int32)
    q = np.empty(n * n, np.int32)
    k = 0
    for r0 in range(n):
        for c0 in range(n):
            if not free[r0, c0] or comp[r0, c0] >= 0:
                continue
            comp[r0, c0] = k
            q[0] = r0 * n + c0
            head, tail = 0, 1
            while head < tail:
                v = q[head]
                head += 1
                r, c = v // n, v % n
                for d in range(4):
                    rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
                    if free[rr, cc] and comp[rr, cc] < 0:
                        comp[rr, cc] = k
                        q[tail] = rr * n + cc
                        tail += 1
            sizes[k] = tail
            k += 1
    return comp, sizes[:k].copy()


@njit(cache=True)
def parents(prev, cur, nprev, ncur):
    """parent[j]: the piece of the turn before that holds piece j; pieces[L]: how many pieces old L is now."""
    n = cur.shape[0]
    parent = np.full(ncur, -1, np.int32)
    pieces = np.zeros(nprev, np.int32)
    for r in range(n):
        for c in range(n):
            j = cur[r, c]
            if j >= 0 and parent[j] < 0:
                parent[j] = prev[r, c]
                pieces[prev[r, c]] += 1
    return parent, pieces


@njit(cache=True)
def barrier(cur, parent, pieces):
    """Filled cells with two pieces of one split among their 8 neighbours -> rows (row, column, the split's old id)."""
    n = cur.shape[0]
    out = np.empty((n * n, 3), np.int32)
    m = 0
    ids = np.empty(8, np.int32)
    for r in range(n):
        for c in range(n):
            if cur[r, c] >= 0:
                continue
            k = 0
            found = -1
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    j = cur[(r + dr) % n, (c + dc) % n]
                    if j < 0 or pieces[parent[j]] < 2:
                        continue
                    for i in range(k):
                        if ids[i] != j and parent[ids[i]] == parent[j]:
                            found = parent[j]
                    ids[k] = j
                    k += 1
            if found >= 0:
                out[m, 0], out[m, 1], out[m, 2] = r, c, found
                m += 1
    return out[:m].copy()


def width(laid, cur, t, k, a, b):
    """The fewest cells, among those free at t - k and filled at t, whose filling separates pieces a and b at t - k
    (counted up to WIDTH_CAP): each such cell carries one route, a piece of turn t carries any number."""
    n = laid.shape[0]
    rs, cs = np.nonzero((laid > t - k) & (laid <= t))
    m = len(rs)
    idx = np.full((n, n), -1, np.int64)
    idx[rs, cs] = np.arange(m)
    nc = int(cur.max()) + 1
    cell_in, cell_out = nc + 2 * np.arange(m), nc + 2 * np.arange(m) + 1
    src, dst, cap = [cell_in], [cell_out], [np.ones(m, np.int64)]
    for d in range(4):
        rr, cc = (rs + DR[d]) % n, (cs + DC[d]) % n
        j, f = idx[rr, cc], cur[rr, cc]
        s = j >= 0
        src += [cell_out[s], cell_out[f >= 0], f[f >= 0]]
        dst += [cell_in[j[s]], f[f >= 0], cell_in[f >= 0]]
        cap += [np.full(s.sum(), BIG), np.full((f >= 0).sum(), BIG), np.full((f >= 0).sum(), BIG)]
    return max_flow(nc + 2 * m, np.concatenate(src).astype(np.int64), np.concatenate(dst).astype(np.int64),
                    np.concatenate(cap).astype(np.int64), int(a), int(b), WIDTH_CAP)


@njit(cache=True)
def max_flow(nodes, src, dst, cap, s, t, limit):
    """Routes from s to t one at a time along the shortest remaining one (every route here carries one unit: it
    crosses a cell of capacity 1), stopping at `limit`."""
    E = len(src)
    to = np.empty(2 * E, np.int64)
    res = np.empty(2 * E, np.int64)
    first = np.full(nodes, -1, np.int64)
    nxt = np.empty(2 * E, np.int64)
    for i in range(E):
        to[2 * i], res[2 * i], nxt[2 * i] = dst[i], cap[i], first[src[i]]
        first[src[i]] = 2 * i
        to[2 * i + 1], res[2 * i + 1], nxt[2 * i + 1] = src[i], 0, first[dst[i]]
        first[dst[i]] = 2 * i + 1
    via = np.empty(nodes, np.int64)
    q = np.empty(nodes, np.int64)
    flow = 0
    while flow < limit:
        via[:] = -1
        via[s] = -2
        q[0] = s
        head, tail = 0, 1
        while head < tail and via[t] == -1:
            v = q[head]
            head += 1
            e = first[v]
            while e >= 0:
                w = to[e]
                if res[e] > 0 and via[w] == -1:
                    via[w] = e
                    q[tail] = w
                    tail += 1
                e = nxt[e]
        if via[t] == -1:
            break
        v = t
        while v != s:
            e = via[v]
            res[e] -= 1
            res[e ^ 1] += 1
            v = to[e ^ 1]
        flow += 1
    return flow


def splits(laid, who, heads, alive, ks=KS, min_width_severed=MIN_WIDTH_SEVERED):
    """Every split of a game, in turn order. The board at turn t is the cells with 0 <= laid <= t."""
    laid = laid.astype(np.int32)
    n = laid.shape[0]
    T = int(laid.max())
    prev, psz = components(~((laid >= 0) & (laid <= 0)))
    for t in range(1, T + 1):
        cur, sz = components(~((laid >= 0) & (laid <= t)))
        parent, pieces = parents(prev, cur, len(psz), len(sz))
        if (pieces > 1).any():
            cells = barrier(cur, parent, pieces)
            for L in np.flatnonzero(pieces > 1):
                ids = np.flatnonzero(parent == L)
                ids = ids[np.argsort(-sz[ids], kind="stable")]
                rank = {int(j): i for i, j in enumerate(ids)}
                mine = cells[cells[:, 2] == L]
                age = t - laid[mine[:, 0], mine[:, 1]]
                by = who[mine[:, 0], mine[:, 1]]
                ev = {"t": t, "old": int(psz[L]), "sizes": [int(s) for s in sz[ids]],
                      "severed": int(sz[ids[1:]].sum()), "barrier": len(mine),
                      "fresh": {k: int((age < k).sum()) for k in ks},
                      "drawers": {k: int(len(set(by[age < k].tolist()))) for k in ks},
                      "ages": [int(a) for a in age], "inside_small": [], "inside_large": 0, "straddlers": []}
                for i in np.flatnonzero(alive[t]):
                    r, c = int(heads[t, i, 0]), int(heads[t, i, 1])
                    touch = {rank[int(cur[(r + DR[d]) % n, (c + DC[d]) % n])] for d in range(4)
                             if int(cur[(r + DR[d]) % n, (c + DC[d]) % n]) in rank}
                    if not touch:
                        continue
                    if len(touch) > 1:
                        nxt = int(cur[heads[t + 1, i, 0], heads[t + 1, i, 1]]) if t + 1 < len(heads) else -1
                        ev["straddlers"].append({"rider": int(i), "closed_it": bool(laid[r, c] == t),
                                                 "entered": rank.get(nxt, -1)})
                    elif touch == {0}:
                        ev["inside_large"] += 1
                    else:
                        ev["inside_small"].append(int(i))
                if ev["severed"] >= min_width_severed:
                    ev["width"] = {k: width(laid, cur, t, k, ids[0], ids[1]) for k in ks}
                yield ev
        prev, psz = cur, sz


def game_rows(path):
    g = np.load(path)
    rows = []
    for ev in splits(g["laid"], g["who"], g["heads"], g["alive"]):
        ev["game"], ev["split"] = str(g["game"]), int(g["seed"]) % 10
        rows.append(ev)
    return rows, int(g["laid"].max())


def pct(x):
    return f"{100 * x:5.1f}%"


def report(path):
    rows = [json.loads(line) for line in gzip.open(path, "rt")]
    meta, rows = rows[0], rows[1:]
    print(f"{meta['games']} games, {meta['turns']} turns, {len(rows)} splits")
    edges = [(1, 9), (10, 19), (20, 99), (100, 999), (1000, 10 ** 9)]
    print("\nsplits by cells severed (per game; share where a living rider is inside a small piece)")
    for lo, hi in edges:
        b = [e for e in rows if lo <= e["severed"] <= hi]
        if b:
            print(f"  {lo:>5}-{min(hi, 16384):<5} {len(b):>7}  {len(b) / meta['games']:6.1f} per game   "
                  f"rider inside small {pct(np.mean([bool(e['inside_small']) for e in b]))}")
    big = [e for e in rows if e["severed"] >= MIN_WIDTH_SEVERED]
    print(f"\nthe {len(big)} splits severing >= {MIN_WIDTH_SEVERED} cells")
    print("  k turns before   width then (cells): median, share 1, share 2-3, share >= 4   "
          "barrier cells still to be laid: median, share >= 10   drawn by 1 / 2 / 3+ riders")
    for k in KS[1:]:
        w = np.array([e["width"][str(k)] for e in big])
        f = np.array([e["fresh"][str(k)] for e in big])
        d = np.array([e["drawers"][str(k)] for e in big])
        print(f"  {k:>4}            {np.median(w):4.0f}  {pct((w == 1).mean())}  {pct(((w >= 2) & (w <= 3)).mean())}  "
              f"{pct((w >= 4).mean())}      {np.median(f):4.0f}  {pct((f >= 10).mean())}      "
              f"{pct((d <= 1).mean())} {pct((d == 2).mean())} {pct((d >= 3).mean())}")
    ages = np.concatenate([np.array(e["ages"]) for e in big])
    print("  age of the barrier's cells when it closes (all cells of all these barriers): "
          + "  ".join(f"<{k}: {pct((ages < k).mean())}" for k in (10, 30, 100, 300)))
    per = np.array([np.mean(np.array(e["ages"]) >= 100) for e in big if e["ages"]])
    print(f"  barriers with at least half their cells older than 100 turns: {pct((per >= 0.5).mean())}")
    st = [(e, s) for e in big for s in e["straddlers"] if s["closed_it"] and s["entered"] >= 0]
    print(f"\nthe rider that closed it, when it then entered one of the pieces ({len(st)} cases): "
          f"entered a smaller piece {pct(np.mean([s['entered'] > 0 for _, s in st]))}")
    small = [e["sizes"][s["entered"]] / e["sizes"][0] for e, s in st if s["entered"] > 0]
    print(f"  of those, the piece entered was under a tenth of the largest: {pct(np.mean(np.array(small) < 0.1))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("games", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    files = sorted(Path(a.games).glob("*.npz"))
    files = files[: a.limit] if a.limit else files
    turns, count = 0, 0
    tmp = Path(a.out + ".part")
    with gzip.open(tmp, "wt") as out, ProcessPoolExecutor(a.workers) as pool:
        for k, (rows, T) in enumerate(pool.map(game_rows, files, chunksize=2)):
            turns += T
            count += len(rows)
            for ev in rows:
                out.write(json.dumps(ev) + "\n")
            if k % 100 == 0:
                print(f"{k + 1}/{len(files)} games, {count} splits", flush=True)
    with gzip.open(a.out, "wt") as out:                                # the header row first
        out.write(json.dumps({"games": len(files), "turns": turns, "ks": KS}) + "\n")
        for line in gzip.open(tmp, "rt"):
            out.write(line)
    tmp.unlink()
    print(f"{len(files)} games, {turns} turns, {count} splits -> {a.out}")


if __name__ == "__main__":
    main()
