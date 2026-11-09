"""The gen-3 generator by the rule fixed before run 4 (Tiago, 2026-11-09):

    python choose_generator.py DIR... --names play=net1 play_b=N1R play_c=N1L play_d=N1LT --base net1
        --candidates N1L N1LT --need 48 --nets net1=PATH N1L=PATH N1LT=PATH --out DECISION.json

Per game, each net's mean rank over its seats; per candidate the paired difference base - candidate (> 0 = better
than the base), 95% t-interval over games. The generator is the candidate with the highest mean among those whose
lower bound is > 0; none: the base. Fewer than --need games: no decision (exit 2). Prints the net's path.
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import sys

T975 = [(5, 2.571), (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]


def tcrit(df):
    return next((t for n, t in T975 if df <= n), 1.96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--need", type=int, required=True)
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = dict(x.split("=", 1) for x in a.names)
    nets = dict(x.split("=", 1) for x in a.nets)
    games, seen = [], set()
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "seed_*.json"))):
            g = json.load(open(f))
            if tuple(g["seeds"]) in seen:
                continue
            seen.add(tuple(g["seeds"]))
            for res in g["results"]:
                per = {}
                for entry, r in zip(g["lineup"], res):
                    key = entry.split(":")[1] if entry.startswith("agents.mcts.") else entry.split(".")[1]
                    per.setdefault(names.get(key, key), []).append(r["rank"])
                games.append({k: st.mean(v) for k, v in per.items()})
    rows = {}
    for c in a.candidates:
        d = [g[a.base] - g[c] for g in games if a.base in g and c in g]
        if len(d) < 2:
            rows[c] = {"n": len(d)}
            continue
        m, h = st.mean(d), tcrit(len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
        rows[c] = {"n": len(d), "mean": m, "low": m - h, "high": m + h}
    for c, r in rows.items():
        print(f"{c} vs {a.base}: " + (f"{r['mean']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}] n={r['n']}" if "mean" in r else f"n={r['n']}"),
              file=sys.stderr)
    if len(games) < a.need:
        print(f"{len(games)} games < {a.need}: no decision", file=sys.stderr)
        sys.exit(2)
    ok = [c for c, r in rows.items() if r.get("low", -1) > 0]
    chosen = max(ok, key=lambda c: rows[c]["mean"]) if ok else a.base
    json.dump({"games": len(games), "base": a.base, "differences": rows, "chosen": chosen, "net": nets[chosen]},
              open(a.out, "w"), indent=1)
    print(nets[chosen])


if __name__ == "__main__":
    main()
