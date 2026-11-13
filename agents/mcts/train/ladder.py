"""The history table the search's simulated opponents draw from (standard.LADDER_SHAPE, standard.ladder_move), fitted
on stored games: counts of the moves riders played in each context, every rung falling back to the coarser rung
below it where its context was seen rarely (experiments/2026-11-13-opponent-history scores the rungs).

    python -m agents.mcts.train.ladder --sources weekly/2026-11-09 weekly/2026-11-10 --skip-team the-gummy-bears \\
        --rungs 2 5 --out agents/mcts/weights/ladder_staff     # -> ladder_staff_r2.npz, ladder_staff_r5.npz
    (--sides: every rung after the first also knows the walls to the left and right: ladder_staff_sides_r2.npz, ...)

Only open-game decisions count: a rider alive, not yet sealed off from every other rider, with two free moves or
more. Before the rider's first turn, and on the rungs that do not know its last turn, left and right are pooled
(each decision counted half as itself and half mirrored), so those rungs have no side of their own.
"""

import argparse
import collections
import itertools
import multiprocessing
from pathlib import Path

import numpy as np

from agents.mcts.standard import LADDER_SHAPE, history_step, ladder_context, mirror_mask, new_history, read_ladder
from tron import archive
from tron.encoding import DC, DR, TURN
from tron.optimized.fill import nb_isolated
from tron.optimized.rules import nb_step

RUNGS = ("legal moves + wall ahead", "+ previous move", "+ straights in a row", "+ side of the last turn",
         "+ side of the turn before", "+ run against the run before", "+ game phase")
SIDE_WALLS = "+ walls left and right"
TABLE_RUNGS = 6          # the search does not know the game's turn: the phase rung is scored, never exported
SIDED = 3                # rungs from this one on know the side of the last turn (one later with side walls)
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


def rung_names(sides=False):
    return RUNGS[:1] + ((SIDE_WALLS,) if sides else ()) + RUNGS[1:]


def rung_keys(ctx, phase=0, sides=False):
    """Each rung's context; with `sides` the walls to the left and right come right after the wall ahead (where
    they predicted our own riders best: experiments/2026-11-13-opponent-history) and stay in every finer rung."""
    mask, w, sl, sr, rb, turned, before, gap = ctx
    base = (mask, w, sl, sr) if sides else (mask, w)
    return [(mask, w)] + ([base] if sides else []) + [
        base + (int(rb == 0 and turned),), base + (rb,), base + (rb, turned), base + (rb, turned, before),
        base + (rb, turned, before, gap), base + (rb, turned, before, gap, phase)]


def flipped(ctx):
    """The context of the decision's mirror image: left and right swapped."""
    mask, w, sl, sr = ctx[:4]
    return (mirror_mask(mask), w, sr, sl) + ctx[4:]


def legal(mask):
    return [m for m in range(3) if mask >> m & 1]


def decision(mask, wall, hist_row, move, turn=0, left=9, right=9):
    """(table context, the move in the table's frame, phase) of one decision; left and right: free cells to the
    rider's sides before a wall (at most 9 counted)."""
    mirrored, ctx = ladder_context(mask, wall, left, right, *hist_row)
    return ctx, MIRROR_MOVE[move] if mirrored else move, phase_bucket(turn)


def game_decisions(job):
    """A stored game's open decisions as (game id, legal mask, wall ahead, history row, move, turn, situation);
    situation = (riders alive, share of the board filled, steps to the nearest other head on the torus, filled cells
    in the 7x7 square around the head, free cells to the left before a wall, to the right; at most 9 counted).
    `skip` holds the seats whose riders are not counted."""
    gid, skip = job
    g = archive.load(gid)
    n = g["size"]
    starts = np.asarray(g["starts"])
    board = np.zeros((n, n), np.uint8)
    if g.get("obstacles") is not None:
        board |= np.asarray(g["obstacles"]).astype(np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    return replay_decisions(gid, board, heads, heading, np.asarray(g["moves"], np.int32), skip)


def shard_decisions(path):
    """game_decisions for a generator's shard (agents/mcts/train/generate.py), whose riders count as sealed off
    where its `isolated` says (the generator's own fill)."""
    from tron.encoding import from_game
    from tron.engine import TronGame
    with np.load(path) as d:
        moves, isolated, obstacles, seed = d["moves"].astype(np.int32), d["isolated"], d["obstacles"], int(d["seed"])
    board, heads, heading, _, _ = from_game(TronGame(n_riders=moves.shape[1], size=obstacles.shape[0], seed=seed))
    board |= obstacles
    return replay_decisions(str(path), board, heads, heading, moves, set(), isolated)


def replay_decisions(gid, board, heads, heading, moves, skip, isolated=None):
    """The open decisions of a game replayed from this start (game_decisions); isolated[turn, rider]: when each
    rider counts as sealed off, else asked of the board."""
    n = board.shape[0]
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
            if isolated is not None:
                sealed[i] = isolated[turn, i]
            elif not sealed[i] and nb_isolated(board, heads, alive, i):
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


def fit_folders(folders, rung=None, sides=False, alpha=ALPHA):
    """(table at `rung` (default the finest), open decisions, games) of every generator shard in `folders`."""
    shards = sorted(f for folder in folders for f in Path(folder).glob("seed_*.npz"))
    if not shards:
        raise ValueError(f"no games to fit a table on in {[str(f) for f in folders]}")
    rows = [row for s in shards for row in shard_decisions(s)]
    ladder = Ladder(rows, alpha, sides=sides)
    return ladder.table(ladder.table_rungs - 1 if rung is None else rung), len(rows), len(shards)


def wall_blind(table):
    """The table with the walls ahead and to both sides at their open-road values (9 or more free cells): riders
    that do not turn away as walls come near, so the search sees gaps being closed. Where straight is not free the
    wall ahead is no choice and stays."""
    out = np.array(table, np.float64)
    out[:] = out[:, :, 4:5, 4:5]
    for mask in range(1, 8, 2):                 # straight free
        out[mask, 1:5] = out[mask, 5:6]
    return out


class Ladder:
    """Counts per rung and context; a rung's distribution is smoothed towards the rung below (rung 0 towards
    uniform over the legal moves) with weight alpha. sides: the rungs after the first know the walls to the left
    and right (rung_keys), one rung more."""

    def __init__(self, rows, alpha=ALPHA, phase="turn", sides=False):
        self.alpha = alpha
        self.phase = PHASES[phase]
        self.sides = sides
        self.names = rung_names(sides)
        self.sided = SIDED + int(sides)
        self.table_rungs = TABLE_RUNGS + int(sides)
        self.counts = [collections.defaultdict(lambda: np.zeros(3)) for _ in self.names]
        for row in rows:
            ctx, mv, _ = decision(*row[1:6], left=row[6][4], right=row[6][5])
            keys = rung_keys(ctx, self.phase(row, False), sides)
            others = rung_keys(flipped(ctx), self.phase(row, True), sides)
            for r, (key, other) in enumerate(zip(keys, others)):
                if r < self.sided or not ctx[5]:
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
        for r, key in enumerate(rung_keys(ctx, phase, self.sides)):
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
        """The search's table (LADDER_SHAPE) at this rung (< table_rungs); contexts that cannot occur (fewer than
        two legal moves) stay zero. Without sides the side-wall axes repeat one another."""
        if not 0 <= rung < self.table_rungs:
            raise ValueError(f"rung {rung}: the table holds rungs 0 to {self.table_rungs - 1}")
        out = np.zeros(LADDER_SHAPE)
        side_axes = [range(s) for s in LADDER_SHAPE[2:4]] if self.sides else [range(1), range(1)]
        rest = [range(s) for s in LADDER_SHAPE[4:-1]]
        for mask, w, *more in itertools.product(range(8), range(LADDER_SHAPE[1]), *side_axes, *rest):
            if len(legal(mask)) < 2:
                continue
            ctx = (mask, w, *more)
            p = self.distributions(ctx)[rung]
            if self.sides:
                out[ctx] = p
            else:
                out[(mask, w, slice(None), slice(None), *more[2:])] = p
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, help="archive sources (tron.archive) to fit on")
    ap.add_argument("--skip-team", default="", help="a team whose riders are not counted (ourselves)")
    ap.add_argument("--rungs", type=int, nargs="+", default=[TABLE_RUNGS - 1], help="one table per rung, one fit")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--sides", action="store_true", help="the walls to the left and right in every rung after the first")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", required=True, help="path prefix: <out>_r<rung>.npz")
    args = ap.parse_args()
    rows, games = collect(set(args.sources), args.skip_team, args.jobs)
    ladder = Ladder(rows, args.alpha, sides=args.sides)
    out = args.out + ("_sides" if args.sides else "")
    print(f"{games} games, {len(rows)} open decisions")
    for rung in args.rungs:
        np.savez_compressed(f"{out}_r{rung}.npz", table=ladder.table(rung))
        print(f"  -> {out}_r{rung}.npz (rung {rung}: {ladder.names[rung]})")


if __name__ == "__main__":
    main()
