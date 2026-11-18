"""The kept-space arena so far: each variant against A (play(), the submitted agent) in the same games, and the space
each one keeps (stats.py).

    python experiments/2026-11-17-kept-space/report.py [results/128]

Per game, a variant's difference = A's mean rank over its two seats - the variant's (> 0: the variant finished ahead).
The interval is a 95% bootstrap over games. Incidents (moves past 1 s) are counted per seat label.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import arena_games, label, table  # noqa: E402

NAMES = {"play": "A (submitted)", "play_b": "B life leaf", "play_c": "C hostile 1:0.5", "play_d": "D rollout 8",
         "play_e": "E life + hostile + rollout + root cut"}


def interval(x, seed=0, resamples=4000):
    x = np.asarray(x, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (resamples, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "128"
    files = sorted(folder.glob("seed_*.json"))
    diffs, ranks, incidents, slow = defaultdict(list), defaultdict(list), defaultdict(int), defaultdict(float)
    for path in files:
        d = json.loads(path.read_text())
        per = defaultdict(list)
        for spec, r in zip(d["lineup"], d["results"][0]):
            who = label(spec)
            per[who].append(r["rank"])
            incidents[who] += r["incidents"]
            if r["times"]:
                slow[who] = max(slow[who], max(r["times"]))
        for who, rs in per.items():
            ranks[who].append(np.mean(rs))
        for who in NAMES:
            if who != "play" and who in per:
                diffs[who].append(np.mean(per["play"]) - np.mean(per[who]))
    print(f"{len(files)} games in {folder}\n")
    print(f"{'seat':<40}{'mean rank':>10}{'vs A':>9}{'95% CI':>20}{'slowest':>9}{'incidents':>10}")
    for who in sorted(ranks, key=lambda w: np.mean(ranks[w])):
        name = NAMES.get(who, who)
        if who in diffs:
            m, lo, hi = interval(diffs[who])
            vs = f"{m:+9.2f}{f'[{lo:+.2f}; {hi:+.2f}]':>20}"
        else:
            vs = f"{'':>9}{'':>20}"
        print(f"{name:<40}{np.mean(ranks[who]):>10.2f}{vs}{slow[who]:>8.2f}s{incidents[who]:>10}")
    print("\nThe space each one keeps (stats.py):")
    table(list(arena_games(folder)), "seat")


if __name__ == "__main__":
    main()
