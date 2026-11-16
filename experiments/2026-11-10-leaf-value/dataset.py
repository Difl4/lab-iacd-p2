"""Positions for learning the search's leaf value: archived games replayed, every EVERY turns, each living rider.

    python dataset.py OUT.npz [--every 10] [--limit N] [--sources loop/gen_002 ...]

Per sample: the numbers the territory pass already gives at a leaf (FEATURES), the rider's 15×15 window (the policy
net's input), the whole board seen from the rider (BOARD: the 128² torus centred on its head and turned so it faces
up, in GRID x GRID blocks, each block counting its cells of each MAPS kind), and the target: the rider's final
place among the riders alive at that position, scaled like the search's values (1 = outlives them all, 0 = first of
them to go, ties halfway), so it is on the scale of agents.mcts.optimized.nb_leaf_value / nb_death_value with n0 =
the riders alive now.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.mcts.optimized import nb_leaf_value  # noqa: E402
from tron import archive  # noqa: E402
from tron.optimized.features import nb_rider_window, nb_territory  # noqa: E402
from tron.optimized.fill import nb_isolated, nb_usable  # noqa: E402
from agents.mcts.value import owners, plug_facts, region_facts  # noqa: E402  (the search's own facts)
from tron.optimized.rules import nb_step  # noqa: E402

TRACKED = ("mine", "share", "region", "plug_kept", "plug_margin", "frontier", "near20", "plug_rank")
LAGS = (1, 3)                                   # samples back: 10 and 30 turns at --every 10
FEATURES = ("leaf_value", "rank_value", "share", "mine", "opp_max", "opp_mean", "alive", "filled", "isolated",
            "usable", "near7", "nearest",
            "frontier", "opening", "bordering", "border_max", "near20",
            "region", "plug_kept", "plug_lost", "plug_dist", "plug_margin",
            "opp_plug_kept_min", "opp_plug_kept_mean", "plug_rank", "opp_plug_margin_min", "opp_plug_margin_mean",
            *(f"{x}_d{10 * lag}" for lag in LAGS for x in TRACKED),
            *(f"opp_{x}_{m}_d{10 * lag}" for lag in LAGS for x in TRACKED for m in ("mean", "min", "max")))
# Only facts measured on the board, no judgement of what is a threat (no thresholds): the model weighs them. In
# order after the basic numbers:
# - "frontier" to "plug_margin": region_facts and plug_facts, measured on the full-resolution board, so a one-cell gap
#   counts exactly;
# - "opp_plug_kept_min" to "opp_plug_margin_mean": the same plug facts of the opponents, and our place by plug_kept
#   among the living (like rank_value, by territory);
# - the rest, the recent past (History): how each TRACKED number changed over the last 10 and 30 turns, ours and the
#   opponents' (mean, fastest fall, fastest rise).
CROP = 15
SIZE, RIDERS = 128, 17
GRID = 16
MAPS = ("trail", "mine", "theirs", "contested", "their heads")


def board_maps(board, owner, heads, heading, alive, me):
    """(len(MAPS), GRID, GRID) uint8: the board centred on rider `me`'s head and turned to face up (as the window),
    each block counting its cells of each kind."""
    n = board.shape[0]
    head_map = np.zeros((n, n), bool)
    for i in np.flatnonzero(alive):
        if i != me:
            head_map[heads[i, 0], heads[i, 1]] = True
    planes = np.stack([board.astype(bool), owner == me, (owner >= 0) & (owner != me), owner == -2, head_map])
    r, c = int(heads[me, 0]), int(heads[me, 1])
    for _ in range(int(heading[me])):                  # np.rot90 moves cell (r, c) to (n - 1 - c, r)
        r, c = n - 1 - c, r
    planes = np.roll(np.rot90(planes, int(heading[me]), (1, 2)), (n // 2 - r, n // 2 - c), (1, 2))
    b = n // GRID
    return planes.reshape(len(MAPS), GRID, b, GRID, b).sum((2, 4)).astype(np.uint8)


def rider_features(board, heads, alive, counts, owner, dist, me, free):
    """The FEATURES of rider `me`; cell counts as fractions of the free cells."""
    n = board.shape[0]
    a = int(alive.sum())
    others = [counts[i] for i in range(len(alive)) if alive[i] and i != me]
    mine = counts[me]
    better = sum(1.0 if c > mine else 0.5 if c == mine else 0.0 for c in others)
    mean = float(np.mean(others)) if others else 0.0
    share = 0.5 if mine + mean == 0 else mine / (mine + mean)
    iso = bool(nb_isolated(board, heads, alive, me))
    usable = nb_usable(board, heads[me, 0], heads[me, 1]) if iso else 0
    d = []
    for i in range(len(alive)):
        if alive[i] and i != me:
            dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
            dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
            d.append((min(dr, n - dr), min(dc, n - dc)))
    near7 = sum(max(x) <= 7 for x in d)
    nearest = min((x[0] + x[1] for x in d), default=n)
    return (nb_leaf_value(board, heads, alive, alive, me, a), (a - 1 - better) / max(1, a - 1), share,
            mine / free, max(others, default=0) / free, mean / free, a / RIDERS, 1 - free / (n * n), float(iso),
            usable / free, near7 / 16, nearest / n, *region_facts(board, owner, dist, me, len(alive), heads),
            *plug_facts(board, heads, alive, me))


def target(ranks, alive, me):
    """Rider `me`'s final place among the riders alive now, scaled to [0, 1] (1 = best)."""
    better = sum(1.0 if ranks[i] < ranks[me] else 0.5 if ranks[i] == ranks[me] else 0.0
                 for i in range(len(alive)) if alive[i] and i != me)
    a = int(alive.sum())
    return (a - 1 - better) / max(1, a - 1)


class History:
    """The last few samples of each rider's TRACKED numbers, for their recent change (see FEATURES)."""

    def __init__(self, riders):
        self.past = [[] for _ in range(riders)]          # per rider, its latest max(LAGS) + 1 tracked vectors

    def record(self, i, values):
        self.past[i] = (self.past[i] + [np.asarray(values, float)])[-(max(LAGS) + 1):]

    def change(self, i, lag):
        """Now minus `lag` samples ago (0 before there is that much past)."""
        p = self.past[i]
        return p[-1] - p[-1 - lag] if len(p) > lag else np.zeros_like(p[-1])

    def features(self, me, rest):
        """Our TRACKED changes over each lag, then each TRACKED number's opponents' mean, min, max."""
        mine = [self.change(me, lag) for lag in LAGS]
        theirs = [np.array([self.change(i, lag) for i in rest]) for lag in LAGS]
        return [*mine[0], *mine[1], *(v for t in theirs for j in range(len(TRACKED))
                                      for v in (t[:, j].mean(), t[:, j].min(), t[:, j].max()))]


def game_samples(g, every, maps_too=True):
    n = g["size"]
    board = np.zeros((n, n), np.uint8)
    if g["obstacles"] is not None:
        board |= g["obstacles"].astype(np.uint8)
    heads = np.ascontiguousarray(g["starts"][:, :2], np.int32)
    heading = np.ascontiguousarray(g["starts"][:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    ranks = np.asarray(g["ranks"], float)
    moves = np.asarray(g["moves"], np.int32)
    feats, wins, maps, ys, meta = [], [], [], [], []
    turn = 0
    win = np.zeros((3, CROP, CROP), np.uint8)
    hist = History(len(heads))
    while alive.sum() > 1 and turn < len(moves):
        if turn % every == 0:
            counts = nb_territory(board, heads, alive)
            owner, dist = owners(board, heads, alive)
            free = max(1, n * n - int(board.sum()))
            living = np.flatnonzero(alive)
            own = {me: rider_features(board, heads, alive, counts, owner, dist, me, free) for me in living}
            kept = {me: own[me][FEATURES.index("plug_kept")] for me in living}
            margin = {me: own[me][FEATURES.index("plug_margin")] for me in living}
            rows = []
            for me in living:
                others = [kept[i] for i in living if i != me]
                better = sum(1.0 if x > kept[me] else 0.5 if x == kept[me] else 0.0 for x in others)
                theirs = [margin[i] for i in living if i != me]
                now = (*own[me], min(others) / free, float(np.mean(others)) / free,
                       (len(living) - 1 - better) / max(1, len(living) - 1), min(theirs), float(np.mean(theirs)))
                rows.append((me, now))
            for me, now in rows:
                hist.record(me, [now[FEATURES.index(x)] for x in TRACKED])
            for me, now in rows:
                rest = np.array([i for i in living if i != me])
                feats.append(np.array((*now, *hist.features(me, rest)), np.float32))
                if maps_too:
                    nb_rider_window(board, heads, heading, alive, me, win)
                    wins.append(win.copy())
                    maps.append(board_maps(board, owner, heads, heading, alive, me))
                ys.append(target(ranks, alive, me))
                meta.append((turn, me))
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    return feats, wins, maps, ys, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="at most this many games (smoke test)")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--no-maps", action="store_true", help="leave out the window and the board blocks")
    a = ap.parse_args()
    names = FEATURES
    rows = [r for r in archive.index() if r["size"] == SIZE and r["riders"] == RIDERS
            and (a.sources is None or r["source"] in a.sources)]
    rows = rows[: a.limit] if a.limit else rows
    F, W, M, Y, T, R, G, S, TEST, SRC = [], [], [], [], [], [], [], [], [], []
    for k, row in enumerate(rows):
        g = archive.load(row["id"])
        f, w, b, y, m = game_samples(g, a.every, not a.no_maps)
        F += f
        W += w
        M += b
        Y += y
        T += [t for t, _ in m]
        R += [r for _, r in m]
        G += [row["id"]] * len(y)
        SRC += [row["source"]] * len(y)
        S += [row.get("seed", -1)] * len(y)
        TEST += [int(row["id"], 16) % 10 == 0] * len(y)
        if k % 50 == 0:
            print(f"{k + 1}/{len(rows)} games, {len(Y)} samples", flush=True)
    maps = {} if a.no_maps else dict(window=np.array(W, np.uint8), board=np.array(M, np.uint8))
    np.savez_compressed(a.out, features=np.array(F, np.float32), **maps,
                        target=np.array(Y, np.float32), turn=np.array(T, np.int32), rider=np.array(R, np.int8),
                        game=np.array(G), seed=np.array(S, np.int64), test=np.array(TEST, bool),
                        source=np.array(SRC),
                        names=np.array(names))
    print(f"{len(rows)} games, {len(Y)} samples ({sum(TEST)} test) -> {a.out}")


if __name__ == "__main__":
    main()
