"""H3's split, by the rule fixed before the result: among the equal-cost splits (1x1600, 2x800, 4x400, 8x200) the highest mean of (agreement with
itself across seeds, agreement with the competition's moves). Prints the number of trees; the table to stderr.
    python choose_split.py label_splits.jsonl budget_compet.jsonl"""
import json, sys
EQUAL = ("1x1600", "2x800", "4x400", "8x200")
key = lambda r: (r["seed"], r["turn"], r["rider"])
splits = {key(r): r for r in map(json.loads, open(sys.argv[1]))}
comp = {key(r): r for r in map(json.loads, open(sys.argv[2]))}
keys = [k for k in splits if k in comp]
def selfa(m): return sum(m[i] == m[j] for i in range(len(m)) for j in range(i + 1, len(m))) / (len(m) * (len(m) - 1) / 2)
def agree(a, b): return sum(x == y for x in a for y in b) / (len(a) * len(b))
score = {}
for s in splits[keys[0]]["moves"]:
    sa = sum(selfa(splits[k]["moves"][s]) for k in keys) / len(keys)
    ca = sum(agree(splits[k]["moves"][s], comp[k]["moves"]) for k in keys) / len(keys)
    score[s] = (sa, ca, (sa + ca) / 2)
    print(f"{s:7s} self {sa:.3f} competition {ca:.3f} mean {(sa + ca) / 2:.3f}", file=sys.stderr)
best = max(EQUAL, key=lambda s: score[s][2])
print(f"chosen (equal cost): {best}", file=sys.stderr)
print(best.split("x")[0])
