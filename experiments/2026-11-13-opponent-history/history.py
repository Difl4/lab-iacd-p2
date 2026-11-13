"""How much of a rider's move history predicts its next move? The ladder of agents/mcts/train/ladder.py, each rung
one context finer than the one before, scored on held-out games by the log-likelihood of the move actually played
(left, straight or right), against today's table (P(straight) by the previous move, the turns sharing the rest).

    python history.py --train weekly/2026-11-09 weekly/2026-11-10 weekly/2026-11-11 weekly/2026-11-12 \
                      --test weekly/2026-11-13 --skip-team the-gummy-bears
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from agents.mcts.train.ladder import ALPHA, PHASES, Ladder, collect, decision, legal  # noqa: E402


def scores(ladder, rows):
    """Per test decision: each rung's log-likelihood of the move played, and today's table's (read from rung 1 of a
    ladder without side walls)."""
    out, today = [], []
    for row in rows:
        _, mask, wall, hist_row, move, turn, situation = row
        ctx, mv, _ = decision(mask, wall, hist_row, move, turn, left=situation[4], right=situation[5])
        probs = ladder.distributions(ctx, ladder.phase(row, False))
        out.append([math.log(max(p[mv], 1e-12)) for p in probs])
        straight = probs[1][0]
        turns = len([m for m in legal(mask) if m != 0])
        today.append(math.log(max(straight if move == 0 else (1 - straight) / turns, 1e-12)))
    return np.array(out), np.array(today)


def by_game_interval(ids, diff, reps=2000, seed=0):
    """Mean of diff per decision with a 95% bootstrap interval over games."""
    ids = np.asarray(ids)
    games = sorted(set(ids))
    sums = np.array([diff[ids == g].sum() for g in games])
    counts = np.array([(ids == g).sum() for g in games])
    rng = np.random.default_rng(seed)
    boot = [sums[pick].sum() / counts[pick].sum()
            for pick in (rng.integers(0, len(games), len(games)) for _ in range(reps))]
    return sums.sum() / counts.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--skip-team", default="", help="a team whose riders are not predicted (ourselves)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=ALPHA, help="smoothing weight towards the coarser rung")
    ap.add_argument("--sides", action="store_true", help="the ladder with the walls to the left and right")
    args = ap.parse_args()
    train, ntr = collect(set(args.train), args.skip_team, args.jobs)
    test, nte = collect(set(args.test), args.skip_team, args.jobs)
    plain, today = scores(Ladder(train, args.alpha), test)
    ladder = Ladder(train, args.alpha, sides=args.sides)
    ll = scores(ladder, test)[0] if args.sides else plain
    names = ladder.names
    last = {name: scores(Ladder(train, args.alpha, name), test)[0][:, -1] for name in PHASES}
    ids = [row[0] for row in test]
    print(f"train {' '.join(args.train)}: {ntr} games, {len(train)} open decisions")
    print(f"test  {' '.join(args.test)}: {nte} games, {len(test)} open decisions; smoothing weight {args.alpha}")
    print("mean log-likelihood of the move played (nats per decision, higher is better); gain over the rung above,")
    print("95% bootstrap interval over test games")
    print(f"  {'today (P(straight) table, turns split evenly)':52s} {today.mean():.4f}")
    for r, name in enumerate(names):
        line = f"  {name:52s} {ll[:, r].mean():.4f}"
        if r:
            m, lo, hi = by_game_interval(ids, ll[:, r] - ll[:, r - 1])
            line += f"   {m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(line)
    for r in (len(names) - 2, len(names) - 1):
        m, lo, hi = by_game_interval(ids, ll[:, r] - today)
        print(f"  {names[r]!r} vs today: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("the last rung split by other measures of the game's state instead of the turn (gain over the rung above):")
    for name, x in last.items():
        m, lo, hi = by_game_interval(ids, x - plain[:, -2])
        print(f"  + {name:50s} {x.mean():.4f}   {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
