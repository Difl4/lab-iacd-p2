"""The tournament so far: tron.evaluate's table, and each minimax against the MCTS and against each other, in the same
games.

    python experiments/2026-11-23-mm-vs-mcts-1s/report.py

"against" is the mean of (the other's rank − the row's rank) over the games, so positive means the row finished
ahead; the interval resamples games. "ahead/behind/level" counts the games.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tron.evaluate import load_report, merge  # noqa: E402

NAMES = {"agents.mcts.sharp:play": "MCTS (submitted)", "agents.mm_table.play:play": "mm_table",
         "agents.mm_brs.play:play": "mm_brs", "agents.mm_paranoid_all.play:play": "mm_paranoid_all",
         "agents.mm_maxn.play:play": "mm_maxn"}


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
        a.name = NAMES.get(spec, spec)
    print(f"{report.games} games, 128², 1 s per move\n")
    print(report)
    for row, spec in enumerate(report.lineup):
        if spec == "agents.mcts.sharp:play":
            continue
        print(f"\n{NAMES[spec] + ' against':<26}{'against':>9}{'95% CI':>18}{'ahead/behind/level':>21}")
        for seat, other in enumerate(report.lineup):
            if seat == row:
                continue
            diff = [game[seat]["rank"] - game[row]["rank"] for game in report.results]
            lo, hi = interval(diff)
            counts = f"{sum(d > 0 for d in diff)}/{sum(d < 0 for d in diff)}/{sum(d == 0 for d in diff)}"
            print(f"{NAMES[other]:<26}{np.mean(diff):>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{counts:>21}")
    codes = {r.code for r in reports}
    if len(codes) > 1:
        print(f"\nWARNING: games from {len(codes)} different code versions")


if __name__ == "__main__":
    main()
