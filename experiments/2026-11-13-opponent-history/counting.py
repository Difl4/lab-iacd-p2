"""Does counting each rider's own moves during the game add to the history table? On held-out games, each decision of a
rider predicted by the shared table (fitted on other days), and by that table corrected with what THIS rider did
earlier in the same game, nothing later. Scored by the log-likelihood of the move played, as history.py.

Corrections, each with a prior strength beta (pseudo-decisions of the shared table):
  ratio    P(straight) times (straights seen + beta) / (straights the table expected + beta), the turns likewise for
           left and right, renormalised: the rider goes straight more or less often than the table says
  own@k    the rider's own counts in the context of rung k, the shared table's distribution there as their prior:
           (counts + beta * shared) / (n + beta)

    python counting.py --train weekly/2026-11-09 weekly/2026-11-10 weekly/2026-11-11 weekly/2026-11-12 \
                       --test weekly/2026-11-13 --skip-team the-gummy-bears
"""

import argparse
import collections
import multiprocessing
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from agents.mcts.train import ladder as L  # noqa: E402
from tron import archive  # noqa: E402

BETAS = (2, 5, 20, 50, 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--skip-team", default="")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    train, ntr = L.collect(set(a.train), a.skip_team, a.jobs)
    work = []
    for r in archive.query():
        if r["source"] in set(a.test):
            work.append((r["id"], {i for i, team in enumerate(r.get("seats") or []) if team == a.skip_team}))
    with multiprocessing.Pool(a.jobs) as pool:
        test = [x for part in pool.map(rows_with_rider, work, chunksize=1) for x in part]
    shared = L.Ladder(train, L.ALPHA)
    print(f"train {' '.join(a.train)}: {ntr} games, {len(train)} decisions; test {' '.join(a.test)}: {len(work)} games, "
          f"{len(test)} decisions")
    for base in (2, 5):
        score(shared, test, base)


def rows_with_rider(job):
    """ladder.replay_decisions' rows, each with its rider (seat) appended: the same replay with the seat kept."""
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
    moves = np.asarray(g["moves"], np.int32)
    out = []
    for i in range(len(heads)):
        if i in skip:
            continue
        others = set(range(len(heads))) - {i}
        out += [row + (i,) for row in L.replay_decisions(gid, board.copy(), heads.copy(), heading.copy(), moves,
                                                          others)]
    return out


def score(shared, test, base):
    """Per decision the log-likelihood under the shared rung `base` and under each correction; printed as gains."""
    test = sorted(test, key=lambda r: (r[0], r[7], r[5]))          # game, rider, turn: each rider's past comes first
    names = ["ratio"] + [f"own@{k}" for k in sorted({1, 2, base})]
    ll = {(n, b): [] for n in names for b in BETAS}
    ll0, ids = [], []
    state = None
    for row in test:
        gid, mask, wall, hist_row, move, turn, situation, rider = row
        if state is None or state[0] != (gid, rider):
            state = ((gid, rider), np.zeros(3), np.zeros(3), collections.defaultdict(lambda: np.zeros(3)))
        _, obs, exp, own = state
        ctx, mv, phase = L.decision(mask, wall, hist_row, move, turn, left=situation[4], right=situation[5])
        dists = shared.distributions(ctx)
        p = dists[base]
        ok = L.legal(ctx[0])
        ll0.append(np.log(max(p[mv], 1e-12)))
        ids.append(gid)
        keys = L.rung_keys(ctx)
        for b in BETAS:
            q = p * (obs + b) / (exp + b)
            q = np.where(np.isin(np.arange(3), ok), q, 0)
            ll["ratio", b].append(np.log(max(q[mv] / q.sum(), 1e-12)))
            for k in sorted({1, 2, base}):
                c = own[k, keys[k]]
                q = (c + b * dists[k]) / (c.sum() + b)
                ll[f"own@{k}", b].append(np.log(max(q[mv], 1e-12)))
        # this decision now joins the rider's past (table frame: mirrored decisions count as their mirror)
        obs[mv] += 1
        exp += p
        for k in sorted({1, 2, base}):
            own[k, keys[k]][mv] += 1
    ll0, ids = np.array(ll0), np.array(ids)
    print(f"\nshared table = rung {base} ({L.RUNGS[base]}): {ll0.mean():.4f} nats per decision. Gain of each "
          "correction (95% bootstrap over test games):")
    for n in names:
        line = f"  {n:8s}"
        for b in BETAS:
            m, lo, hi = interval(ids, np.array(ll[n, b]) - ll0)
            line += f"  b={b}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]"
        print(line)


def interval(ids, diff, reps=1000, seed=0):
    games = sorted(set(ids))
    sums = np.array([diff[ids == g].sum() for g in games])
    counts = np.array([(ids == g).sum() for g in games])
    rng = np.random.default_rng(seed)
    boot = [sums[p].sum() / counts[p].sum() for p in (rng.integers(0, len(games), len(games)) for _ in range(reps))]
    return sums.sum() / counts.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


if __name__ == "__main__":
    main()
