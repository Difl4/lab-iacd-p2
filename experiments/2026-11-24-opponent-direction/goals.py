"""Does a rider turn toward a goal read off the whole board some turns before? (24 Nov, Tiago: where a rider goes
depends on the whole board; a whole-board analysis is affordable once per real move, at the root, not per simulated
move.) Every EVERY turns of each staff game, for each open rider, goal points from the whole board:
  territory  the centre of the cells it reaches first
  border     the centre of its cells next to another rider's
  nearest    the nearest other rider's head
Then, for each of its turns with both sides free in the next LAG turns, whether it turned to the side whose cell is
nearer the goal point (torus distance; a tie is no call). Reported by lag, so a goal's staleness shows.
    python goals.py TRANSCRIPTS.zip"""
import re
import sys
import zipfile
from collections import defaultdict, deque

import numpy as np
from numba import njit

from data.import_games import parse_transcript
from tron.encoding import DC, DR, TURN
from tron.optimized.fill import nb_isolated
from tron.optimized.rules import nb_step

EVERY, LAG = 15, 14


@njit
def owners(board, heads, alive):
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    own = np.full((n, n), -1, np.int32)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    tail = 0
    for i in range(alive.shape[0]):
        if alive[i]:
            dist[heads[i, 0], heads[i, 1]] = 0
            own[heads[i, 0], heads[i, 1]] = i
            qr[tail], qc[tail] = heads[i, 0], heads[i, 1]
            tail += 1
    h = 0
    while h < tail:
        r, c = qr[h], qc[h]
        h += 1
        for k in range(4):
            rr, cc = (r + DR[k]) % n, (c + DC[k]) % n
            if board[rr, cc]:
                continue
            if dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                own[rr, cc] = own[r, c]
                qr[tail], qc[tail] = rr, cc
                tail += 1
            elif dist[rr, cc] == dist[r, c] + 1 and own[rr, cc] != own[r, c]:
                own[rr, cc] = -2
    return own


def centre(cells, head, n):
    """The mean of the cells' offsets from the head, each wrapped to [-n/2, n/2): a point, possibly off the grid."""
    if len(cells) == 0:
        return None
    off = (cells - head + n // 2) % n - n // 2
    return head + off.mean(0)


def tdist(a, b, n):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % n
    return np.minimum(d, n - d).sum()


def main(zpath):
    z = zipfile.ZipFile(zpath)
    hits = defaultdict(lambda: np.zeros((LAG + 1, 2)))         # goal -> per lag (toward, calls)
    for name in sorted(x for x in z.namelist() if re.match(r"\d{4}-\d\d-\d\d/\d+\.txt$", x)):
        g = parse_transcript(z.read(name).decode())
        n, k = g["size"], len(g["teams"])
        mv = g["moves"].astype(np.int32)
        board = np.zeros((n, n), np.uint8)
        heads = g["starts"][:, :2].astype(np.int32).copy()
        heading = g["starts"][:, 2].astype(np.int32).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(k, np.bool_)
        death = np.full(k, -1, np.int32)
        sealed = np.zeros(k, np.bool_)
        goals = {}                                              # (rider) -> (turn set, {goal: point})
        for t in range(len(mv)):
            if alive.sum() <= 1:
                break
            for i in np.flatnonzero(alive):
                if not sealed[i] and nb_isolated(board, heads, alive, i):
                    sealed[i] = True
            if t % EVERY == 0 and t > 0:
                own = owners(board, heads, alive)
                rows, cols = np.nonzero(own >= 0)
                who = own[rows, cols]
                nb = np.zeros_like(own, dtype=bool)             # cells next to another rider's
                for d in range(4):
                    sh = np.roll(np.roll(own, DR[d], 0), DC[d], 1)
                    nb |= (sh >= 0) & (sh != own)
                for i in np.flatnonzero(alive & ~sealed):
                    mine = np.stack([rows[who == i], cols[who == i]], 1)
                    bord = mine[nb[mine[:, 0], mine[:, 1]]] if len(mine) else mine
                    others = [j for j in np.flatnonzero(alive) if j != i]
                    near = min(others, key=lambda j: tdist(heads[j], heads[i], n)) if others else None
                    goals[i] = (t, {"territory": centre(mine, heads[i], n), "border": centre(bord, heads[i], n),
                                    "nearest": None if near is None else heads[near].astype(float)})
            for i in np.flatnonzero(alive & ~sealed):
                m = mv[t, i]
                if m == 0 or i not in goals or t - goals[i][0] > LAG:
                    continue
                cells = []
                for side in (1, 2):
                    hh = (heading[i] + TURN[side]) % 4
                    cells.append(((heads[i, 0] + DR[hh]) % n, (heads[i, 1] + DC[hh]) % n))
                if board[cells[0]] or board[cells[1]]:
                    continue
                lag = t - goals[i][0]
                for gname, pt in goals[i][1].items():
                    if pt is None:
                        continue
                    dl, dr_ = tdist(cells[0], pt, n), tdist(cells[1], pt, n)
                    if abs(dl - dr_) < 1e-9:
                        continue
                    toward = (m == 1) == (dl < dr_)
                    hits[gname][lag] += (toward, 1)
            nb_step(board, heads, heading, alive, death, t, mv[t])
        print(name, flush=True, file=sys.stderr)
    for gname, h in hits.items():
        rates = h[:, 0] / np.maximum(h[:, 1], 1)
        bands = [(0, 0), (1, 4), (5, 9), (10, 14)]
        txt = "  ".join(f"lag {a}-{b}: {h[a:b + 1, 0].sum() / max(h[a:b + 1, 1].sum(), 1):.3f} ({int(h[a:b + 1, 1].sum())})"
                        for a, b in bands)
        print(f"{gname:10s} toward the goal: {txt}")


if __name__ == "__main__":
    main(sys.argv[1])
