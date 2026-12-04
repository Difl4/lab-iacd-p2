"""The margin table the margin seat searches with (agents/mcts/weights/margin_table.json): for each contact group
(the share of our territory at the root that some opponent reaches less than K steps after us, cut at CUTS) and each
depth 0..DEPTH_MARGIN_CAP, the margin in steps that makes the search's own lines give us, on average, the cells the
real game gave (measure.py, MARGIN_OURS=search). Grouping by contact predicted held-out games' cells better than one
margin for all, and grouping by the turn worse (README). Where little of our land is in reach (row 0) the measured
"margin" is 13-20 steps: an overcount no opponent can be causing, which a margin can only absorb by handing them
cells far from them; that row is 0 (ZERO). --by phase instead: no margin without contact, and with it a row per
game phase (the turn at the root, cut at PHASES), so the opening takes its own (24 Nov, Tiago).

A first table is that margin. A later one is measured with the margin seat (MARGIN_SEAT=margin), its table in place:
the margin its own lines need is then the next table (what is left over is that minus --base), and where no
position measures a cell, --base's value stays; repeating until they agree is the fixed point.
Each band's row is made non-decreasing in depth (pooled where it dips) and never below 0.

    python table.py OUT.json PART.npz... [--base TABLE.json]"""
import argparse
import json

import numpy as np

CUTS = (0.18, 0.97)        # the measured 627 positions' terciles of the contact share
ZERO = (0,)
PHASES = (120, 240)


def margins(real, sim, K, idx, d):
    """The margin (steps, interpolated) that makes the positions idx's table boards at depth d give the real cells;
    nan when no line reaches d or the margin falls outside the histogram."""
    idx = idx[np.isfinite(sim[idx, d, 0])]
    if len(idx) == 0:
        return np.nan
    r = real[idx, d, K + 1:].sum()
    s = sim[idx, d][:, ::-1].cumsum(-1)[:, ::-1].sum(0)          # s[K + m + 1]: cells with gap > m
    ms = np.arange(-K - 1, K)
    j = np.searchsorted(-s, -r)
    if j == 0 or j >= len(s):
        return np.nan
    return ms[j - 1] + (s[j - 1] - r) / (s[j - 1] - s[j])


def reachable(hist0, K):
    """The contact share of each position from its depth-0 gap histogram: our cells (gap > 0) less those at gap K
    (won by K steps or more, or out of every opponent's reach), over our cells."""
    ours = hist0[:, K + 1:].sum(1)
    return 1 - hist0[:, -1] / np.maximum(ours, 1)


def non_decreasing(row):
    """Pool adjacent violators: the closest non-decreasing row (nan entries take the value before them)."""
    row = np.array(row, float)
    for i in range(len(row)):
        if not np.isfinite(row[i]):
            row[i] = row[i - 1] if i else 0.0
    blocks = [[v, 1] for v in row]
    out = []
    for v, w in blocks:
        out.append([v, w])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, w2 = out.pop()
            v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    return np.concatenate([[v] * w for v, w in out])


def build(real, sim, key, K, cap, base=None, cuts=CUTS, zero=()):
    """A row per group of `key` (cut at `cuts`), the rows in `zero` all 0."""
    group = np.digitize(key, cuts)
    table = np.zeros((len(cuts) + 1, cap + 1))
    for b in range(len(cuts) + 1):
        if b in zero:
            continue
        idx = np.flatnonzero(group == b)
        row = [0.0] + [margins(real, sim, K, idx, d) for d in range(1, cap + 1)]
        if base is not None:
            row = [base[b][d] if not np.isfinite(x) else x for d, x in enumerate(row)]
        table[b] = np.maximum(non_decreasing(row), 0.0)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--base")
    ap.add_argument("--by", choices=("contact", "phase"), default="contact")
    a = ap.parse_args()
    parts = [np.load(p) for p in a.parts]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    K, D = int(parts[0]["K"]), int(parts[0]["D"])
    base = json.load(open(a.base))["margin"] if a.base else None
    real = cat("real").astype(float)
    share = reachable(real[:, 0], K)
    if a.by == "contact":
        table = build(real, cat("sim"), share, K, D, base, CUTS, ZERO)
        head = dict(by="contact share (table.reachable)", cuts=list(CUTS))
    else:
        key = np.where(share < CUTS[0], 0, 1 + np.digitize(cat("turn"), PHASES))
        table = build(real, cat("sim"), key, K, D, base, (0.5, 1.5, 2.5), ZERO)
        head = dict(by="no contact (share below cuts[0]): row 0; else the turn, cut at phases", cuts=[CUTS[0]],
                    phases=list(PHASES))
    json.dump(dict(**head, K=K, cap=D, margin=np.round(table, 3).tolist(),
                   positions=int(len(cat("turn"))), games=int(len(np.unique(cat("game")))),
                   base=a.base, parts=a.parts), open(a.out, "w"), indent=1)
    for b, row in enumerate(table):
        print(f"contact group {b}:", " ".join(f"{x:.2f}" for x in row[1:]))


if __name__ == "__main__":
    main()
