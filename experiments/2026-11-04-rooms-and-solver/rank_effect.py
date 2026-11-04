"""What does filling better do to the rank? After isolation riders cannot interact, so a rider's death
turn is its isolation turn + cells filled + 1, and the order of those turns is the ranking. For every
isolated greedy_space rider that died, its rank is recomputed with the look-ahead fill and with a
perfect fill (its colour bound), everyone else unchanged:

  A: the others as they really played;
  B: every other isolated rider fills perfectly (a stand-in for strong opponents in the endgame).

Riders alive at the end of a game count as never dying, so passing them is never credited.

    python rank_effect.py [results json]
"""

import json
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INF = float("inf")


def rank(me, others):
    better = sum(o > me for o in others)
    tied = sum(o == me for o in others)
    return better + (tied + 2) / 2          # 1 = best; ties share the mean of their places


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / f"{socket.gethostname()}.json"
    data = json.loads(path.read_text())
    by_game = {}
    for x in data["regions"]:
        by_game.setdefault(x["game"], {})[x["rider"]] = x
    out = {"A": [], "B": []}
    for g in data["games"]:
        deaths = [INF if d is None else d for d in g["deaths"]]
        iso = by_game.get(g["game"], {})
        perfect = list(deaths)
        for j, x in iso.items():
            if not x["agent_censored"]:
                perfect[j] = x["turn"] + x["bound"] + 1
        for i, x in iso.items():
            if x["agent"] != "greedy_space" or x["agent_censored"] or x["bound"] == 0:
                continue
            for scenario, base in (("A", deaths), ("B", perfect)):
                others = [base[j] for j in range(len(deaths)) if j != i]
                actual = rank(deaths[i], others)
                ahead = rank(x["turn"] + x["fill_lookahead"] + 1, others)
                best = rank(x["turn"] + x["bound"] + 1, others)
                out[scenario].append((actual - ahead, actual - best))
    for scenario, rows in out.items():
        a = np.array(rows)
        if not len(a):
            continue
        print(f"scenario {scenario}: {len(a)} isolated greedy_space riders")
        for k, name in ((0, "look-ahead fill"), (1, "perfect fill   ")):
            gain = a[:, k]
            boot = [np.random.default_rng(s).choice(gain, len(gain)).mean() for s in range(2000)]
            print(f"  {name}: mean rank gain {gain.mean():+.2f} places [95% CI {np.percentile(boot, 2.5):+.2f}, "
                  f"{np.percentile(boot, 97.5):+.2f}]; gains >= 1 place: {np.mean(gain >= 1):.0%}; "
                  f"loses places: {np.mean(gain < 0):.0%}; max {gain.max():+.1f}")


if __name__ == "__main__":
    main()
