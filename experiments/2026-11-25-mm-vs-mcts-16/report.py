"""The tournament so far: tron.evaluate's table (the twelve MCTS seats pooled), and each minimax against the MCTS and
against the other minimax, in the same games.

    python experiments/2026-11-25-mm-vs-mcts-16/report.py

"against MCTS" is the mean over the games of (the mean rank of the twelve MCTS seats − the minimax's rank); against a
minimax it is (its rank − the row's rank). Positive means the row finished ahead; the interval resamples games.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tron.evaluate import load_report, merge  # noqa: E402

MCTS = "agents.mcts.sharp:play"


def name(spec):
    return "MCTS (submitted)" if spec == MCTS else spec.split(".")[1]


def interval(x, resamples=5000, seed=0):
    x = np.asarray(x, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (resamples, len(x)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    files = sorted((HERE / "results").glob("seed_*.json"))
    if not files:
        print("no games yet")
        return
    reports = [load_report(f) for f in files]
    report = merge(reports)
    for spec, a in report.agents.items():
        a.name = name(spec)
    print(f"{report.games} games, 16 riders on 128², 1 s per move\n")
    print(report)
    mcts = [seat for seat, spec in enumerate(report.lineup) if spec == MCTS]
    minimax = [seat for seat, spec in enumerate(report.lineup) if spec != MCTS]
    for row in minimax:
        print(f"\n{name(report.lineup[row]) + ' against':<26}{'against':>9}{'95% CI':>18}{'ahead/behind/level':>21}")
        diff = [np.mean([game[s]["rank"] for s in mcts]) - game[row]["rank"] for game in report.results]
        lo, hi = interval(diff)
        counts = f"{sum(d > 0 for d in diff)}/{sum(d < 0 for d in diff)}/{sum(d == 0 for d in diff)}"
        print(f"{'MCTS (mean of 12 seats)':<26}{np.mean(diff):>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{counts:>21}")
        for seat in minimax:
            if seat == row:
                continue
            diff = [game[seat]["rank"] - game[row]["rank"] for game in report.results]
            lo, hi = interval(diff)
            counts = f"{sum(d > 0 for d in diff)}/{sum(d < 0 for d in diff)}/{sum(d == 0 for d in diff)}"
            print(f"{name(report.lineup[seat]):<26}{np.mean(diff):>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{counts:>21}")
    codes = {r.code for r in reports}
    if len(codes) > 1:
        print(f"\nWARNING: games from {len(codes)} different code versions")


if __name__ == "__main__":
    main()
