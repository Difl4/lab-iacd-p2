"""Per game, each arm's mean place; paired difference base - arm (> 0 = arm ahead), normal 95% interval over games.
usage: matches.py GAMES_DIR BASE_AGENT"""
import glob, json, math, statistics as st, sys
d, base = sys.argv[1], sys.argv[2]
games = []
for f in sorted(glob.glob(f"{d}/seed_*.json")):
    g = json.load(open(f)); per = {}
    for a, r in zip(g["lineup"], g["results"][0]):
        per.setdefault(a, []).append(r["rank"])
    games.append({a: st.mean(v) for a, v in per.items()})
print(d, len(games), "games")
for a in sorted({k for g in games for k in g}):
    x = [g[base] - g[a] for g in games if a in g and base in g]
    m = st.mean(g[a] for g in games if a in g)
    if a == base or len(x) < 2: print(f"  {a:40s} mean place {m:.2f}"); continue
    mm = st.mean(x); h = 1.96 * st.stdev(x) / math.sqrt(len(x))
    print(f"  {a:40s} mean place {m:.2f}  {base.split(':')[-1]}-minus-arm {mm:+.2f} [{mm-h:+.2f}, {mm+h:+.2f}] ahead {sum(v>0 for v in x)}/{len(x)}")
