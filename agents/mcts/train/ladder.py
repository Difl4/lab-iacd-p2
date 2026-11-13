"""The history table the search's simulated opponents draw from (standard.LADDER_SHAPE, standard.ladder_move), fitted
on stored games: counts of the moves riders played in each context, every rung falling back to the coarser rung
below it where its context was seen rarely (experiments/2026-11-13-opponent-history scores the rungs).

    python -m agents.mcts.train.ladder --sources weekly/2026-11-09 weekly/2026-11-10 --skip-team the-gummy-bears \\
        --rungs 2 5 --out agents/mcts/weights/ladder_staff     # -> ladder_staff_r2.npy, ladder_staff_r5.npy

Only open-game decisions count: a rider alive, not yet sealed off from every other rider, with two free moves or
more. Before the rider's first turn, and on the rungs that do not know its last turn, left and right are pooled
(each decision counted half as itself and half mirrored), so those rungs have no side of their own.
"""

import argparse
import collections
import itertools
import multiprocessing

import numpy as np

from agents.mcts.standard import LADDER_SHAPE, history_step, ladder_context, mirror_mask, new_history
from tron import archive
from tron.encoding import DC, DR, TURN
from tron.optimized.fill import nb_isolated
from tron.optimized.rules import nb_step

RUNGS = ("legal moves + wall ahead", "+ previous move", "+ straights in a row", "+ side of the last turn",
         "+ side of the turn before", "+ run against the run before", "+ game phase")
TABLE_RUNGS = 6          # the search does not know the game's turn: the phase rung is scored, never exported
SIDED = 3                # rungs from this one on know the side of the last turn
ALPHA = 50.0             # experiments/2026-11-13-opponent-history: 5, 50 and 500 compared
MIRROR_MOVE = (0, 2, 1)


def phase_bucket(turn):
    return 0 if turn < 100 else 1 if turn < 300 else 2 if turn < 600 else 3


def _bucket(x, edges):
    return sum(x >= e for e in edges)


def _side_walls(row, flip):
    """(the table frame's left, its right) free cells before a wall, bucketed: the frame is mirrored when the
    rider's last turn was right (ladder_context), and once more for the pooled mirror image (flip)."""
    left, right = row[6][4], row[6][5]
    if (row[3][1] == 2) != flip:
        left, right = right, left
    return _bucket(left, (2, 3, 5, 9)), _bucket(right, (2, 3, 5, 9))


#: what the last rung splits by: functions of a decision row (game_decisions) and of whether the row is being
#: counted as its mirror image; only "turn" is unknown to play()
PHASES = {
    "turn": lambda row, flip: phase_bucket(row[5]),
    "riders alive": lambda row, flip: _bucket(row[6][0], (7, 11, 15)),
    "board filled": lambda row, flip: _bucket(row[6][1], (0.05, 0.15, 0.30)),
    "nearest head": lambda row, flip: _bucket(row[6][2], (4, 8, 16)),
    "crowding 7x7": lambda row, flip: _bucket(row[6][3], (4, 9, 17)),
    "walls left and right": _side_walls,
}


def rung_keys(ctx, phase=0):
    mask, w, rb, turned, before, gap = ctx
    return [(mask, w), (mask, w, int(rb == 0 and turned)), (mask, w, rb), (mask, w, rb, turned),
            (mask, w, rb, turned, before), (mask, w, rb, turned, before, gap),
            (mask, w, rb, turned, before, gap, phase)]


def legal(mask):
    return [m for m in range(3) if mask >> m & 1]


def decision(mask, wall, hist_row, move, turn=0):
    """(table context, the move in the table's frame, phase) of one decision."""
    mirrored, ctx = ladder_context(mask, wall, *hist_row)
    return ctx, MIRROR_MOVE[move] if mirrored else move, phase_bucket(turn)


def game_decisions(job):
    """A stored game's open decisions as (game id, legal mask, wall ahead, history row, move, turn, situation);
    situation = (riders alive, share of the board filled, steps to the nearest other head on the torus, filled cells
    in the 7x7 square around the head, free cells to the left before a wall, to the right; at most 9 counted). `skip` holds the seats whose riders are not counted."""
    gid, skip = job
    g = archive.load(gid)
    n = g["size"]
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    board = np.zeros((n, n), np.uint8)
    if g.get("obstacles") is not None:
        board |= np.asarray(g["obstacles"]).astype(np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    k = len(heads)
    alive = np.ones(k, np.bool_)
    death = np.full(k, -1, np.int32)
    hist = new_history(k)
    sealed = np.zeros(k, np.bool_)
    rows, turn = [], 0
    while turn < len(moves) and alive.sum() > 1:
        for i in np.flatnonzero(alive):
            if i in skip:
                continue
            if not sealed[i] and nb_isolated(board, heads, alive, i):
                sealed[i] = True
            if sealed[i]:
                continue
            mask = 0
            for m in range(3):
                h = (heading[i] + TURN[m]) % 4
                if board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0:
                    mask |= 1 << m
            if len(legal(mask)) < 2:
                continue
            wall = 0
            while mask & 1 and wall < 9 and board[(heads[i, 0] + DR[heading[i]] * (wall + 1)) % n,
                                                  (heads[i, 1] + DC[heading[i]] * (wall + 1)) % n] == 0:
                wall += 1
            others = [j for j in np.flatnonzero(alive) if j != i]
            dr = np.abs(heads[others, 0] - heads[i, 0])
            dc = np.abs(heads[others, 1] - heads[i, 1])
            nearest = int((np.minimum(dr, n - dr) + np.minimum(dc, n - dc)).min())
            rr = (heads[i, 0] + np.arange(-3, 4)) % n
            cc = (heads[i, 1] + np.arange(-3, 4)) % n
            side = []
            for m in (1, 2):
                h = (heading[i] + TURN[m]) % 4
                d = 0
                while d < 9 and board[(heads[i, 0] + DR[h] * (d + 1)) % n, (heads[i, 1] + DC[h] * (d + 1)) % n] == 0:
                    d += 1
                side.append(d)
            situation = (int(alive.sum()), float(np.count_nonzero(board)) / (n * n), nearest,
                         int(np.count_nonzero(board[np.ix_(rr, cc)])), side[0], side[1])
            rows.append((gid, mask, wall, tuple(int(x) for x in hist[i]), int(moves[turn][i]), turn, situation))
        for i in np.flatnonzero(alive):
            history_step(hist, i, int(moves[turn][i]))
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    return rows


def collect(sources, skip_team="", jobs=8):
    """Every open decision of the archive's games from these sources, and the number of games."""
    work = []
    for r in archive.query():
        if r["source"] in sources:
            work.append((r["id"], {i for i, team in enumerate(r.get("seats") or []) if team == skip_team}))
    with multiprocessing.Pool(jobs) as pool:
        return [x for part in pool.map(game_decisions, work, chunksize=1) for x in part], len(work)


class Ladder:
    """Counts per rung and context; a rung's distribution is smoothed towards the rung below (rung 0 towards
    uniform over the legal moves) with weight alpha."""

    def __init__(self, rows, alpha=ALPHA, phase="turn"):
        self.alpha = alpha
        self.phase = PHASES[phase]
        self.counts = [collections.defaultdict(lambda: np.zeros(3)) for _ in RUNGS]
        for row in rows:
            ctx, mv, _ = decision(*row[1:6])
            flipped = (mirror_mask(ctx[0]),) + ctx[1:]
            for r, (key, other) in enumerate(zip(rung_keys(ctx, self.phase(row, False)),
                                                 rung_keys(flipped, self.phase(row, True)))):
                if r < SIDED or not ctx[3]:
                    self.counts[r][key][mv] += 0.5
                    self.counts[r][other][MIRROR_MOVE[mv]] += 0.5
                else:
                    self.counts[r][key][mv] += 1

    def distributions(self, ctx, phase=0):
        """Each rung's distribution over the table's three moves in this context."""
        ok = legal(ctx[0])
        parent = np.zeros(3)
        parent[ok] = 1 / len(ok)
        out = []
        for r, key in enumerate(rung_keys(ctx, phase)):
            c = self.counts[r].get(key)
            p = np.zeros(3)
            if c is None:
                p[ok] = parent[ok]
            else:
                p[ok] = (c[ok] + self.alpha * parent[ok]) / (c[ok].sum() + self.alpha)
            out.append(p)
            parent = p
        return out

    def table(self, rung):
        """The search's table (LADDER_SHAPE) at this rung (< TABLE_RUNGS); contexts that cannot occur (fewer than
        two legal moves) stay zero."""
        if not 0 <= rung < TABLE_RUNGS:
            raise ValueError(f"rung {rung}: the table holds rungs 0 to {TABLE_RUNGS - 1}")
        out = np.zeros(LADDER_SHAPE)
        for ctx in itertools.product(*(range(s) for s in LADDER_SHAPE[:-1])):
            if len(legal(ctx[0])) >= 2:
                out[ctx] = self.distributions(ctx)[rung]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, help="archive sources (tron.archive) to fit on")
    ap.add_argument("--skip-team", default="", help="a team whose riders are not counted (ourselves)")
    ap.add_argument("--rungs", type=int, nargs="+", default=[TABLE_RUNGS - 1], help="one table per rung, one fit")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", required=True, help="path prefix: <out>_r<rung>.npy")
    args = ap.parse_args()
    rows, games = collect(set(args.sources), args.skip_team, args.jobs)
    ladder = Ladder(rows, args.alpha)
    print(f"{games} games, {len(rows)} open decisions")
    for rung in args.rungs:
        np.save(f"{args.out}_r{rung}.npy", ladder.table(rung))
        print(f"  -> {args.out}_r{rung}.npy (rung {rung}: {RUNGS[rung]})")


if __name__ == "__main__":
    main()
