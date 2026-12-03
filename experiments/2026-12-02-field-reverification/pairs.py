"""The paired field games as one small file: per seed both arms played, the test seat's place in each arm, its seat
and the game's length. usage: pairs.py OUT.json VARIANT_DIR SHARP_DIR [VARIANT_DIR2 SHARP_DIR2 ...]"""
import glob
import json
import os
import sys

out, rows = sys.argv[1], []
for da, db in zip(sys.argv[2::2], sys.argv[3::2]):
    a = {os.path.basename(f): f for f in glob.glob(f"{da}/seed_*.json")}
    b = {os.path.basename(f): f for f in glob.glob(f"{db}/seed_*.json")}
    for k in sorted(set(a) & set(b)):
        ga, gb = json.load(open(a[k])), json.load(open(b[k]))
        ta, tb = ga["session"]["test_seat"], gb["session"]["test_seat"]
        assert ta == tb and ga["lineup"][:ta] == gb["lineup"][:tb], k          # same seat, same opponents
        rows.append(dict(seed=ga["seeds"][0], seat=ta, variant=ga["results"][0][ta]["rank"],
                         sharp=gb["results"][0][tb]["rank"], turns=len(ga["moves"][0]),
                         incidents=int(ga["results"][0][ta]["incidents"]) + int(gb["results"][0][tb]["incidents"])))
rows.sort(key=lambda r: r["seed"])
json.dump(rows, open(out, "w"), indent=0)
d = [r["variant"] - r["sharp"] for r in rows]
print(len(rows), "pairs; mean variant - sharp", round(sum(d) / len(d), 3))
