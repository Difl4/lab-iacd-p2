"""The isolated regions of real games, measured: size, rooms, choke cells, holes, width, colour bound,
and (for small regions) the exact longest path, by branch and bound. Writes results/regions.npz and results/<host>.json.

A rider is isolated when no living opponent's head touches its region (the free cells it can still
reach): from then on nothing anyone else does changes how long it can live. Each rider is recorded
once, on the first turn it is isolated, with the number of turns it then survived ("agent_used"). Games: the 10 seeded 14-rider games of
experiments/2026-11-04-bitboards (10 greedy_space + 4 safe_random).

    python harvest.py [games] [riders] [lineup]   # lineup: mixed (default, 10 greedy + rest random), greedy, wander
"""

import json
import platform
import socket
import subprocess
import sys
from collections import defaultdict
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
STEPS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ORACLE_MAX_CELLS = 80          # exhaustive search only below this size
ORACLE_BUDGET = 2_000_000_000  # search nodes per region (branch and bound)


@njit
def region_of(board, r, c):
    """Free cells reachable from the head at (r, c), the head itself excluded (a 0/1 mask)."""
    n = board.shape[0]
    seen = np.zeros((n, n), np.uint8)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    tail = 0
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        nr, nc = (r + dr) % n, (c + dc) % n
        if board[nr, nc] == 0 and not seen[nr, nc]:
            seen[nr, nc] = 1
            qr[tail], qc[tail] = nr, nc
            tail += 1
    head = 0
    while head < tail:
        cr, cc = qr[head], qc[head]
        head += 1
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = (cr + dr) % n, (cc + dc) % n
            if board[nr, nc] == 0 and not seen[nr, nc]:
                seen[nr, nc] = 1
                qr[tail], qc[tail] = nr, nc
                tail += 1
    return seen


@njit
def longest_path(nbr, colour, starts, budget):
    """Longest simple path through the region graph from any start cell: branch and bound.

    A branch is cut when the cells so far plus the colour bound of the cells still reachable from its
    end cannot beat the best path found. Returns (path as cell indices, 1 if proven optimal else 0)."""
    n = nbr.shape[0]
    used = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int64)
    nxt = np.empty(n, np.int64)
    best_path = np.empty(n, np.int64)
    seen = np.zeros(n, np.int64)
    queue = np.empty(n, np.int64)
    best, stamp, nodes = 0, 0, 0
    for s in starts:
        stack[0] = s
        nxt[0] = 0
        used[s] = True
        depth = 1
        if best < 1:
            best = 1
            best_path[0] = s
        while depth > 0:
            nodes += 1
            if nodes > budget:
                for i in range(depth):
                    used[stack[i]] = False
                return best_path[:best].copy(), 0
            v = stack[depth - 1]
            if nxt[depth - 1] == 0:
                stamp += 1
                seen[v] = stamp
                queue[0] = v
                head, tail, a, b = 0, 1, 0, 0
                while head < tail:
                    u = queue[head]
                    head += 1
                    for k in range(4):
                        w = nbr[u, k]
                        if w >= 0 and not used[w] and seen[w] != stamp:
                            seen[w] = stamp
                            queue[tail] = w
                            tail += 1
                            if colour[w] == colour[v]:
                                b += 1
                            else:
                                a += 1
                if depth + 2 * min(a, b) + (1 if a > b else 0) <= best:
                    used[v] = False
                    depth -= 1
                    continue
            k = nxt[depth - 1]
            moved = False
            while k < 4:
                w = nbr[v, k]
                k += 1
                if w >= 0 and not used[w]:
                    nxt[depth - 1] = k
                    used[w] = True
                    stack[depth] = w
                    nxt[depth] = 0
                    depth += 1
                    if depth > best:
                        best = depth
                        best_path[:depth] = stack[:depth]
                    moved = True
                    break
            if not moved:
                used[v] = False
                depth -= 1
    return best_path[:best].copy(), 1


def colour_bound(cells, head):
    """2 * min(a, b) + (a > b): a counts the cells of the colour entered first (opposite to the head)."""
    first = 1 - (head[0] + head[1]) % 2
    a = int(sum((r + c) % 2 == first for r, c in cells))
    b = len(cells) - a
    return a, b, min(len(cells), 2 * min(a, b) + (1 if a > b else 0))


def rooms(cells, head):
    """Biconnected components (Tarjan, iterative) of the region graph with the head as one more vertex.

    Returns (articulation cells, list of components as vertex sets). The head is vertex -1."""
    index = {cell: i for i, cell in enumerate(cells)}
    adj = defaultdict(list)
    for (r, c), i in index.items():
        for dr, dc in STEPS:
            j = index.get(((r + dr) % N, (c + dc) % N))
            if j is not None:
                adj[i].append(j)
    for dr, dc in STEPS:                                   # the head joins the cells it can enter
        j = index.get(((head[0] + dr) % N, (head[1] + dc) % N))
        if j is not None:
            adj[-1].append(j)
            adj[j].append(-1)
    disc, low, cut, comps, edges = {}, {}, set(), [], []
    t = 0
    for root in [-1, *range(len(cells))]:
        if root in disc or root not in adj:
            continue
        disc[root] = low[root] = t
        t += 1
        children = 0
        stack = [(root, None, iter(adj[root]))]
        while stack:
            v, parent, it = stack[-1]
            advanced = False
            for w in it:
                if w == parent:
                    continue
                if w not in disc:
                    disc[w] = low[w] = t
                    t += 1
                    edges.append((v, w))
                    stack.append((w, v, iter(adj[w])))
                    if v == root:
                        children += 1
                    advanced = True
                    break
                if disc[w] < disc[v]:
                    edges.append((v, w))
                    low[v] = min(low[v], disc[w])
            if advanced:
                continue
            stack.pop()
            if stack:
                u = stack[-1][0]
                low[u] = min(low[u], low[v])
                if low[v] >= disc[u]:
                    if u != root:
                        cut.add(u)
                    comp = set()
                    while True:
                        e = edges.pop()
                        comp.update(e)
                        if e == (u, v):
                            break
                    comps.append(comp)
        if children > 1:
            cut.add(root)
    return cut, comps


def holes_and_width(vertex_cells):
    """Holes (independent cycles not explained by 2x2 blocks: E - V + 1 - F) and width
    (min over rows and columns of the most cells in one line) of one room."""
    s = set(vertex_cells)
    V = len(s)
    E = sum(((r + 1) % N, c) in s for r, c in s) + sum((r, (c + 1) % N) in s for r, c in s)
    F = sum(((r + 1) % N, c) in s and (r, (c + 1) % N) in s and ((r + 1) % N, (c + 1) % N) in s for r, c in s)
    rows, cols = defaultdict(int), defaultdict(int)
    for r, c in s:
        rows[r] += 1
        cols[c] += 1
    return E - V + 1 - F, min(max(rows.values()), max(cols.values()))


def analyse(board, head):
    mask = region_of(board, head[0], head[1])
    cells = [tuple(map(int, rc)) for rc in zip(*np.nonzero(mask))]
    if not cells:
        return None
    a, b, bound = colour_bound(cells, head)
    cut, comps = rooms(cells, head)
    cell_of = {i: cell for i, cell in enumerate(cells)}
    big = [c for c in comps if len(c) >= 3]                # a room has a cycle; 2-vertex parts are corridor steps
    room_stats = [holes_and_width([cell_of[v] for v in c if v != -1]) for c in big]
    out = {"size": len(cells), "a": a, "b": b, "bound": bound, "chokes": len(cut - {-1}),
           "rooms": len(big), "corridor_cells": len(set().union(*(c for c in comps if len(c) == 2)) - {-1}
                                                     - set().union(set(), *big)) if comps else 0,
           "room_sizes": sorted((len(c - {-1}) for c in big), reverse=True),
           "rooms_with_holes": sum(h > 0 for h, _ in room_stats),
           "max_room_width": max((w for _, w in room_stats), default=1)}
    if len(cells) <= ORACLE_MAX_CELLS:
        index = {cell: i for i, cell in enumerate(cells)}
        nbr = np.full((len(cells), 4), -1, np.int64)
        for (r, c), i in index.items():
            for k, (dr, dc) in enumerate(STEPS):
                nbr[i, k] = index.get(((r + dr) % N, (c + dc) % N), -1)
        starts = np.array([index[((head[0] + dr) % N, (head[1] + dc) % N)] for dr, dc in STEPS
                           if ((head[0] + dr) % N, (head[1] + dc) % N) in index], np.int64)
        colour = np.array([(r + c) % 2 for r, c in cells], np.int64)
        best, proven = longest_path(nbr, colour, starts, ORACLE_BUDGET)
        out["longest"], out["proven"] = len(best), bool(proven)
        out["longest_path"] = [list(cells[i]) for i in best]
    return out, mask


def game(seed, records, masks, boards, R=R, lineup="mixed"):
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
    if lineup == "greedy":
        policies = [greedy] * R
    elif lineup == "wander":                         # half greedy_space, half wandering riders (wander.py)
        from wander import nb_policy as wander
        policies = [greedy] * (R // 2) + [wander] * (R - R // 2)
    else:
        policies = [greedy] * 10 + [rnd] * (R - 10)
    done = set()
    turn, separation = 0, None
    while alive.sum() > 1 and turn < 2000:
        moves = np.array([policies[i](board, heads, heading, alive, i, rng.random()) if alive[i] else 0
                          for i in range(R)], np.int64)
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
        isolated_now = 0
        for i in range(R):
            if not alive[i]:
                continue
            mask = region_of(board, heads[i, 0], heads[i, 1])
            touched = any(mask[(heads[j, 0] + dr) % N, (heads[j, 1] + dc) % N]
                          for j in range(R) if j != i and alive[j] for dr, dc in STEPS)
            if touched:
                continue
            isolated_now += 1
            if i in done:
                continue
            done.add(i)
            result = analyse(board, (int(heads[i, 0]), int(heads[i, 1])))
            if result is None:
                continue
            stats, mask = result
            stats.update({"game": seed, "rider": i, "turn": turn,
                          "agent": ("greedy_space" if i < R // 2 else "wander") if lineup == "wander" else
                                   "greedy_space" if lineup == "greedy" or i < 10 else "safe_random",
                          "head": [int(heads[i, 0]), int(heads[i, 1])], "index": len(masks)})
            records.append(stats)
            masks.append(mask)
            boards.append(board.copy())
        if separation is None and isolated_now == alive.sum():
            separation = turn
    for rec in records:                       # what the agent itself made of its region
        if rec["game"] == seed:
            i = rec["rider"]
            # cells filled after isolation: the fatal move enters a trail and fills nothing
            rec["agent_used"] = int(death[i] - rec["turn"] - 1 if death[i] >= 0 else turn - rec["turn"])
            rec["agent_censored"] = bool(death[i] < 0)   # still alive when the game ended
    return separation, turn, [int(t) if t >= 0 else None for t in death]   # None: alive at the end


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    riders = int(sys.argv[2]) if len(sys.argv) > 2 else R
    lineup = sys.argv[3] if len(sys.argv) > 3 else "mixed"
    tag = "" if (riders, lineup) == (R, "mixed") else f"-{riders}-{lineup}"
    records, masks, boards, games_info = [], [], [], []
    for seed in range(games):
        separation, end, deaths = game(seed, records, masks, boards, riders, lineup)
        games_info.append({"game": seed, "separation_turn": separation, "end_turn": end, "deaths": deaths})
        print(f"game {seed}: full separation at turn {separation}, game over at {end}")
    np.savez_compressed(HERE / "results" / f"regions{tag}.npz", masks=np.array(masks, np.uint8),
                        boards=np.array(boards, np.uint8))
    sh = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()  # noqa: E731
    out = HERE / "results" / f"{socket.gethostname()}{tag}.json"
    out.write_text(json.dumps({"riders": riders, "lineup": lineup, "games": games_info, "regions": records, "python": platform.python_version(),
                               "numpy": np.__version__, "commit": sh("git", "rev-parse", "HEAD"),
                               "dirty": bool(sh("git", "status", "--porcelain"))}, indent=1))
    print(f"{len(records)} isolated regions; wrote {out}")


if __name__ == "__main__":
    main()
