"""The paired result of a run: ranks from the archive (data/games), turns sealed off and times from results/<run>_seats.json.

    python experiments/2026-11-10-life-leaf/report.py                       # life-leaf/run1: territory vs life
    python experiments/2026-11-10-life-leaf/report.py --source puct/run1 --seats experiments/2026-11-10-puct/results/run1_seats.json --base puct1.0

Per game, each variant's mean over its seats; the difference is (variant - base) for turns and (base - variant) for
ranks, so > 0 always means the variant did better on ranks. 95% t-intervals over games.
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from tron import archive

HERE = Path(__file__).parent
T975 = {20: 2.086, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def interval(values):
    m = st.mean(values)
    t = next((T975[k] for k in sorted(T975) if len(values) - 1 <= k), 1.96)
    h = t * st.stdev(values) / math.sqrt(len(values))
    return f"{m:+7.2f} [{m - h:+7.2f}; {m + h:+7.2f}]" if abs(m) < 10 else f"{m:+7.0f} [{m - h:+7.0f}; {m + h:+7.0f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--source", help="archive source (default life-leaf/<run>)")
    ap.add_argument("--base", default="territory")
    ap.add_argument("--seats", help="the run's summarise.py file (default results/<run>_seats.json here)")
    a = ap.parse_args()
    source = a.source or f"life-leaf/{a.run}"
    seats = json.loads(Path(a.seats or HERE / "results" / f"{a.run}_seats.json").read_text())
    games = []
    for row in archive.query(source=source):
        per = {}
        for name, rank, seat in zip(row["seats"], row["ranks"], seats[str(row["seed"])]):
            per.setdefault(name, []).append((rank, seat))
        games.append(per)
    variants = sorted({v for g in games for v in g} - {"greedy_space"})
    moves = sum(s["moves"] for g in seats.values() for s in g)
    print(f"{source}: {len(games)} games, {moves} moves, slowest {max(s['slowest_ms'] for g in seats.values() for s in g):.0f} ms, "
          f"incidents {sum(s['incidents'] for g in seats.values() for s in g)}")
    for v in variants + (["greedy_space"] if any("greedy_space" in g for g in games) else []):
        print(f"  mean rank {v:14s} {st.mean(st.mean(r for r, _ in g[v]) for g in games):.2f}")

    def mean(g, v, f):
        xs = [f(s) for _, s in g[v] if s["sealed"] is not None]
        return st.mean(xs) if xs else None

    for v in variants:
        if v == a.base:
            continue
        print(f"{v} against {a.base} (per game, 95% interval):")
        print(f"  ranks better by          {interval([st.mean(r for r, _ in g[a.base]) - st.mean(r for r, _ in g[v]) for g in games])}")
        for label, f in (("turn sealed off", lambda s: s["sealed"]),
                         ("turns lived after", lambda s: s["survived"] - s["sealed"]),
                         ("turns lived in all", lambda s: s["survived"])):
            d = [mean(g, v, f) - mean(g, a.base, f) for g in games
                 if mean(g, v, f) is not None and mean(g, a.base, f) is not None]
            print(f"  {label:24s} {interval(d)}  n={len(d)}")
    capped = sum(any(s["survived"] >= 3000 for s in g) for g in seats.values())
    print(f"games reaching the 3000-turn limit: {capped} of {len(seats)}")


if __name__ == "__main__":
    main()
