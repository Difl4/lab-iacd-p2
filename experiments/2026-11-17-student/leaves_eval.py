"""How close are the stale root context and the re-read one to the true leaf context (leaves.py's output)? Per part
of the context and per leaf depth: R^2 against the true context, pooled over the part's numbers (1 = exact, 0 = no better than the mean, < 0 worse).

    python leaves_eval.py LEAVES.npz
"""
import json
import sys

import numpy as np

PARTS = {"forecast kept (own territory)": range(0, 5), "forecast cells (board)": range(5, 10),
         "cut losses (own territory)": range(10, 13), "territory now": range(13, 14),
         "CNN features at head": range(14, 46), "CNN features over territory": range(46, 78)}
DEPTHS = ((1, 3), (5, 8), (11, 15), (20, 40))


def r2(x, y):
    """Pooled over the part's numbers (squared errors summed / variances summed): a number that hardly varies
    cannot dominate, as it did averaged one by one (a near-constant trunk feature gave R^2 of -10^5)."""
    return float(1 - ((x - y) ** 2).mean(0).sum() / max(y.var(0).sum(), 1e-12))


def main():
    d = np.load(sys.argv[1])
    true, stale, reread, depth = d["true"], d["stale"], d["reread"], d["depth"]
    out = {"leaves": len(true), "roots": int(len(set(d["root"].tolist())))}
    for name, idx in PARTS.items():
        idx = list(idx)
        row = {}
        for lo, hi in DEPTHS:
            m = (depth >= lo) & (depth <= hi)
            row[f"{lo}-{hi}"] = {"stale": round(r2(stale[m][:, idx], true[m][:, idx]), 3),
                                 "reread": round(r2(reread[m][:, idx], true[m][:, idx]), 3), "n": int(m.sum())}
        row["all"] = {"stale": round(r2(stale[:, idx], true[:, idx]), 3), "reread": round(r2(reread[:, idx], true[:, idx]), 3)}
        out[name] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
