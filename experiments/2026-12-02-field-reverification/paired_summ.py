"""Paired field3 result: the test seat's place, exploit vs deployed, on the seeds both arms finished (same seed = same
lineup, same 15 opponents, same seat). usage: paired_summ.py DIR_A DIR_B [DIR_A2 DIR_B2 ...] (pairs of arm folders)"""
import glob, json, os, sys
import numpy as np

pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
diffs, a_pl, b_pl, inc, stats = [], [], [], 0, []
for da, db in pairs:
    ra = {os.path.basename(f): json.load(open(f)) for f in glob.glob(f"{da}/seed_*.json")}
    rb = {os.path.basename(f): json.load(open(f)) for f in glob.glob(f"{db}/seed_*.json")}
    for k in sorted(set(ra) & set(rb)):
        pa = ra[k]["results"][0][ra[k]["session"]["test_seat"]]; pb = rb[k]["results"][0][rb[k]["session"]["test_seat"]]
        a_pl.append(pa["rank"]); b_pl.append(pb["rank"]); diffs.append(pa["rank"] - pb["rank"])
        inc += int(pa["incidents"]) + int(pb["incidents"])
        if "test_stats" in ra[k]["session"]: stats.append(ra[k]["session"]["test_stats"])
d = np.array(diffs, float); n = len(d)
if n:
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    print(f"{n} paired seeds: place A {np.mean(a_pl):.2f}  B {np.mean(b_pl):.2f}  A - B {d.mean():+.2f} +- {1.96 * se:.2f} (95%; < 0 = A better)  "
          f"A better {int((d < 0).sum())}, worse {int((d > 0).sum())}, equal {int((d == 0).sum())}; incidents {inc}")
    if stats:
        m = sum(s["moves"] for s in stats)
        print(f"  A's tracker: leaned on {sum(s['labelled_moves'] for s in stats) / m:.2f} of moves, {1000 * sum(s['seconds'] for s in stats) / m:.0f} ms/move")
else:
    print("no paired seeds yet")
