"""Paired report: per game, each arm's mean rank over its seats; difference = base - arm (> 0 = arm better)."""
import argparse, glob, json, math, os, statistics as st

T975 = {n: t for n, t in [(5, 2.571), (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]}


def tcrit(df):
    for n in sorted(T975):
        if df <= n:
            return T975[n]
    return 1.96


ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--names", nargs="+", required=True, help="entry=NAME, e.g. play=A play_b=H1")
ap.add_argument("--base", required=True)
a = ap.parse_args()
names = dict(x.split("=") for x in a.names)

games, slow, times_all = [], 0, []
for d in a.dirs:
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "seed_*.json"))):
        g = json.load(open(f))
        for res in g["results"]:
            per = {}
            for entry, r in zip(g["lineup"], res):
                key = entry.split(":")[1] if entry.startswith("agents.mcts.") else entry.split(".")[1]
                per.setdefault(names.get(key, key), []).append(r["rank"])
                t = r.get("times", [])
                times_all += t
                slow += sum(x > 1.0 for x in t)
            games.append({k: st.mean(v) for k, v in per.items()})

print(f"{len(games)} games from {', '.join(a.dirs)}")
if times_all:
    print(f"moves: {len(times_all)}, > 1 s: {slow}, max {max(times_all):.3f} s")
arms = sorted({k for g in games for k in g})
for arm in arms:
    print(f"  mean rank {arm:8s} {st.mean(g[arm] for g in games):6.2f}")
print(f"difference vs {a.base} (rank units, > 0 = better than {a.base}), 95% t-interval:")
for arm in arms:
    if arm == a.base:
        continue
    d = [g[a.base] - g[arm] for g in games]
    m, se = st.mean(d), st.stdev(d) / math.sqrt(len(d))
    h = tcrit(len(d) - 1) * se
    print(f"  {arm:8s} {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]  n={len(d)}")
