"""Choose the lifetime estimate by how well it orders riders, not by least squares (fit.py must run first).

The leaf only compares riders, so what matters is the order. Among riders still in contact, any estimate
k * owned + c orders them as territory does; it changes only how a rider in contact compares with one sealed off
(whose estimate is the colour bound of its region). So: try a grid of (k, c) and of a front weight f, score each by
the share of pairs ordered right in the TRAINING games, keep the best, and report it on the TEST games.

    python experiments/2026-11-10-life-leaf/rank_fit.py       # appends to results/fit.txt
"""

import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def pairs(rows):
    """Every pair (longer, shorter) of riders sampled at the same turn of the same game, with known order."""
    key = np.char.add(np.char.add(rows["game"].astype(str), ":"), rows["turn"].astype(str))
    order = np.argsort(key, kind="stable")
    sorted_keys = key[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    ends = np.r_[starts[1:], len(order)]
    longer, shorter = [], []
    for s, e in zip(starts, ends):
        idx = order[s:e]
        for a, b in itertools.combinations(idx, 2):
            if rows["lived"][a] == rows["lived"][b]:
                continue
            x, y = (a, b) if rows["lived"][a] > rows["lived"][b] else (b, a)
            if not rows["censored"][y]:
                longer.append(x)
                shorter.append(y)
    return np.array(longer), np.array(shorter)


def share(score, longer, shorter):
    a, b = score[longer], score[shorter]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def estimate(rows, k, f, c):
    bound = np.minimum(rows["owned"], 2 * np.minimum(rows["even"], rows["owned"] - rows["even"]) + 1)
    contact = np.maximum(0.0, k * rows["owned"] + f * rows["front"] + c)
    return np.where(rows["front"] > 0, contact, bound)


def main():
    rows = dict(np.load(HERE / "results" / "rows.npz"))
    train = {k: v[~rows["test"]] for k, v in rows.items()}
    test = {k: v[rows["test"]] for k, v in rows.items()}
    tl, ts = pairs(train)
    el, es = pairs(test)
    grid = []
    for k in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        for f in (-2.0, -1.0, 0.0, 1.0, 2.0):
            for c in (0.0, 100.0, 250.0, 500.0):
                grid.append((share(estimate(train, k, f, c), tl, ts), k, f, c))
    grid.sort(reverse=True)
    best = grid[0]
    lines = [f"rank fit: {len(tl)} training pairs, {len(el)} test pairs; best 5 on training (share, k, f, c):"]
    lines += [f"  {s:.4f}  k={k} f={f} c={c}" for s, k, f, c in grid[:5]]
    lines.append("on the test games:")
    lines.append(f"  territory              {share(test['owned'].astype(float), el, es):.4f}")
    lines.append(f"  territory + colour bound when sealed (k=1, f=0, c=0) {share(estimate(test, 1, 0, 0), el, es):.4f}")
    _, k, f, c = best
    lines.append(f"  best of the grid (k={k}, f={f}, c={c})    {share(estimate(test, k, f, c), el, es):.4f}")
    text = "\n".join(lines)
    with open(HERE / "results" / "fit.txt", "a") as out:
        out.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
