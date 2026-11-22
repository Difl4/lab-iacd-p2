"""More trees in parallel, or one deeper tree? (the 9 Nov splits, rescored 21 Nov.) results/label_splits.jsonl
(choose_split.py: 300 opening positions, each searched by TxN trees x iterations, 4 seeds) scored against a strong
reference: one net-guided tree of 50,000 iterations searched twice (results/budget_knee.jsonl), only the positions where
those two agree. Also one tree of 800/1600/3200 (budget_knee) and the competition setting, 8 trees at the 1 s budget
(results/budget_compet.jsonl, the majority of its runs). Agreement = the share of a setting's runs that pick the
reference's move; differences with a bootstrap 95% interval over positions.

choose_split.py had scored each setting against its own seeds' majority, which favours many shallow trees (they agree
with each other); against the deep reference the order reverses.

    python depth_vs_parallel.py
"""
import collections
import json
import random
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def rows():
    splits = [json.loads(line) for line in open(R / "label_splits.jsonl")]
    knee = {(d["seed"], d["turn"], d["rider"]): d for d in map(json.loads, open(R / "budget_knee.jsonl"))}
    compet = {(d["seed"], d["turn"], d["rider"]): d for d in map(json.loads, open(R / "budget_compet.jsonl"))}
    out = []
    for d in splits:
        k = (d["seed"], d["turn"], d["rider"])
        ref = knee[k]["moves"]["50000"]
        if ref[0] != ref[1]:
            continue                                   # the reference itself unsure
        majority = collections.Counter(compet[k]["moves"]).most_common(1)[0][0]
        out.append((ref[0], majority, d["moves"], knee[k]["moves"]))
    return out, len(splits)


def main():
    pos, total = rows()
    print(f"{len(pos)} of {total} positions with a consistent 50,000-iteration reference")
    res = {}
    for c in ["1x1600", "2x800", "4x400", "8x200", "4x800", "8x400", "4x1600", "8x800", "8x1600"]:
        res[c] = [sum(m == x[0] for m in x[2][c]) / len(x[2][c]) for x in pos]
    for b in ["800", "1600", "3200"]:
        res[f"1x{b} (one tree)"] = [sum(m == x[0] for m in x[3][b]) / len(x[3][b]) for x in pos]
    res["competition 8x~2900"] = [float(x[1] == x[0]) for x in pos]
    for c, a in res.items():
        print(f"  {c:22s} agreement {sum(a) / len(a):.3f}")
    rng = random.Random(0)
    for a, b in [("1x1600", "8x200"), ("1x1600", "4x400"), ("1x1600", "2x800"), ("8x1600", "1x1600 (one tree)"),
                 ("1x3200 (one tree)", "8x400")]:
        d = [x - y for x, y in zip(res[a], res[b])]
        boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
        print(f"  {a} - {b}: {sum(d) / len(d):+.3f} [{boot[100]:+.3f}, {boot[3899]:+.3f}]")


if __name__ == "__main__":
    main()
