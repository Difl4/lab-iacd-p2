"""The tables of README.md from results/riders.jsonl (deaths.py).

    python report.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ORDER = ["mm_paranoid_all", "mm_fill", "mm_ordering", "mm_table", "mm_brs", "mm_brs_table", "mm_maxn", "mm_offensive",
         "mcts", "greedy_space"]
ENDS = [("sealed", "own"), ("sealed", "team"), ("sealed", "outsider"), ("sealed", "other"),
        ("head-on", "team"), ("head-on", "outsider"), ("crash", None), ("alive", None)]


def kind(r):
    return (r["end"], r.get("by") if r["end"] in ("sealed", "head-on") else None)


def label(k):
    return k[0] if k[1] is None else f"{k[0]}/{k[1]}"


def main():
    rows = [json.loads(line) for line in open(HERE / "results/riders.jsonl")]
    by = defaultdict(list)
    for r in rows:
        by[r["agent"]].append(r)
    agents = [a for a in ORDER if a in by]

    print(f"{len(rows)} riders, {len({(r['game'], r['seed']) for r in rows})} games\n")
    print("## How each rider ended (share of its riders; mean rank in brackets)\n")
    print("| agent | n | " + " | ".join(label(k) for k in ENDS) + " |")
    print("|---|---|" + "---|" * len(ENDS))
    for a in agents:
        rs = by[a]
        cells = []
        for k in ENDS:
            sub = [r for r in rs if kind(r) == k]
            cells.append(f"{100 * len(sub) / len(rs):.0f}% ({np.mean([r['rank'] for r in sub]):.1f})" if sub else "—")
        print(f"| `{a}` | {len(rs)} | " + " | ".join(cells) + " |")

    print("\n## Sealing ourselves in (own seals)\n")
    print("| agent | own seals | turn (median) | region (median) | an open move existed | open move's region "
          "(median) | rank, open move existed | rank, no open move |")
    print("|---|---|---|---|---|---|---|---|")
    for a in agents:
        own = [r for r in by[a] if kind(r) == ("sealed", "own")]
        if not own:
            continue
        opened = [r for r in own if any(not x["sealed"] for x in r["alts"])]
        closed = [r for r in own if r not in opened]
        big = [max(x["region"] for x in r["alts"] if not x["sealed"]) for r in opened]
        print(f"| `{a}` | {len(own)} | {np.median([r['sealed'] for r in own]):.0f} | "
              f"{np.median([r['region'] for r in own]):.0f} | {100 * len(opened) / len(own):.0f}% | "
              f"{np.median(big) if big else float('nan'):.0f} | "
              f"{np.mean([r['rank'] for r in opened]) if opened else float('nan'):.2f} | "
              f"{np.mean([r['rank'] for r in closed]) if closed else float('nan'):.2f} |")

    print("\n## Sealed riders: region, turn, and the solver's fill\n")
    print("| agent | sealed | turn (median) | region (median) | region < 500 | reached turn 2000 | "
          "filled / bound (died) | cells lost to the fill (died, mean) |")
    print("|---|---|---|---|---|---|---|---|")
    for a in agents:
        s = [r for r in by[a] if r["end"] == "sealed"]
        died = [r for r in s if r["died"]]
        ratio = sum(r["filled"] for r in died) / max(1, sum(r["bound"] for r in died))
        print(f"| `{a}` | {len(s)} | {np.median([r['sealed'] for r in s]):.0f} | "
              f"{np.median([r['region'] for r in s]):.0f} | {100 * np.mean([r['region'] < 500 for r in s]):.0f}% | "
              f"{100 * np.mean([not r['died'] for r in s]):.0f}% | {100 * ratio:.1f}% | "
              f"{np.mean([r['bound'] - r['filled'] for r in died]):.1f} |")

    print("\n## Rank against the region at the seal (all minimax, sealed riders)\n")
    mm = [r for r in rows if r["agent"].startswith("mm_") and r["end"] == "sealed"]
    bins = [0, 250, 500, 1000, 1500, 2000, 10 ** 6]
    print("| region | riders | mean rank | own seal |")
    print("|---|---|---|---|")
    for lo, hi in zip(bins, bins[1:]):
        sub = [r for r in mm if lo <= r["region"] < hi]
        if sub:
            print(f"| {lo}–{hi if hi < 10 ** 6 else '∞'} | {len(sub)} | {np.mean([r['rank'] for r in sub]):.2f} | "
                  f"{100 * np.mean([r['by'] == 'own' for r in sub]):.0f}% |")

    print("\n## Who sealed the minimax riders sealed by someone else\n")
    print(Counter(r.get("sealer") for r in mm if r["by"] in ("team", "outsider")).most_common())
    print("\n## Head-on and crash, minimax: free moves at the turn before\n")
    for e in ("head-on", "crash"):
        sub = [r for r in rows if r["agent"].startswith("mm_") and r["agent"] != "mm_offensive" and r["end"] == e]
        print(e, len(sub), Counter(r["free_moves"] for r in sub))


if __name__ == "__main__":
    main()
