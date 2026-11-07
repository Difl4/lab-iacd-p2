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


def effects(data):
    """{scenario: {fill: (mean gain, CI low, CI high, share gaining >= 1 place, share losing, riders)}}."""
    by_game = {}
    for x in data["regions"]:
        by_game.setdefault(x["game"], {})[x["rider"]] = x
    rows = {"A": [], "B": []}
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
                rows[scenario].append((actual - rank(x["turn"] + x["fill_lookahead"] + 1, others),
                                       actual - rank(x["turn"] + x["bound"] + 1, others)))
    out = {}
    for scenario, r in rows.items():
        a = np.array(r)
        out[scenario] = {}
        for k, name in ((0, "lookahead"), (1, "perfect")):
            gain = a[:, k]
            boot = [np.random.default_rng(s).choice(gain, len(gain)).mean() for s in range(2000)]
            out[scenario][name] = (gain.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5),
                                   np.mean(gain >= 1), np.mean(gain < 0), len(gain))
    return out


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / f"{socket.gethostname()}.json"
    for scenario, fills in effects(json.loads(path.read_text())).items():
        for name, (mean, lo, hi, gain1, lose, n) in fills.items():
            print(f"scenario {scenario}, {name} fill ({n} riders): mean rank gain {mean:+.2f} [95% CI {lo:+.2f}, {hi:+.2f}]; "
                  f"gains >= 1 place {gain1:.0%}; loses places {lose:.0%}")


if __name__ == "__main__":
    main()
