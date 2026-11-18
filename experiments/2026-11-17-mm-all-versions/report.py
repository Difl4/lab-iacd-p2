"""The tournament so far: tron.evaluate's table, and each minimax against every other seat in the same games.

    python experiments/2026-11-17-mm-all-versions/report.py

"against" is the mean of (the other's rank − the minimax's rank) over the games, so positive means the minimax
finished ahead; the interval resamples games. "ahead" counts the games where the minimax finished ahead, behind or
level.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tron.evaluate import load_report, merge  # noqa: E402

NAMES = {f"agents.{a}.play:play": a for a in ("mm_paranoid_all", "mm_fill", "mm_ordering", "mm_table", "mm_brs",
                                             "mm_brs_table", "mm_maxn", "mm_offensive")}
MINIMAX = ["agents.mm_maxn.play:play", "agents.mm_offensive.play:play"]   # the new ones, against every other seat


def interval(x, resamples=5000, seed=0):
    x = np.asarray(x, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (resamples, len(x)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    folders = sorted((p for p in (HERE / "results").iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    for folder in folders:
        files = sorted(folder.glob("seed_*.json"))
        if not files:
            continue
        report = merge([load_report(f) for f in files])
        for spec, a in report.agents.items():
            a.name = NAMES.get(spec, spec)
        print(f"\n## {folder.name}² — {report.games} games\n")
        print(report)
        for minimax in MINIMAX:
            mm = report.lineup.index(minimax)
            print(f"\n{NAMES[minimax] + ' against':<20}{'against':>9}{'95% CI':>18}{'ahead/behind/level':>21}")
            for seat, spec in enumerate(report.lineup):
                if seat == mm:
                    continue
                diff = [game[seat]["rank"] - game[mm]["rank"] for game in report.results]
                lo, hi = interval(diff)
                counts = f"{sum(d > 0 for d in diff)}/{sum(d < 0 for d in diff)}/{sum(d == 0 for d in diff)}"
                print(f"{NAMES[spec]:<20}{np.mean(diff):>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{counts:>21}")
        codes = {r.code for r in map(load_report, files)}
        if len(codes) > 1:
            print(f"WARNING: games from {len(codes)} different code versions")


if __name__ == "__main__":
    main()
