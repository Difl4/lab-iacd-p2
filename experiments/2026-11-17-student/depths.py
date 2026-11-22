"""How far below the root the search's leaves are (17 Nov: 43 stored positions, one tree, 1 s; node depth median 11,
p90 ~30, max 75), and so how old the root CNN's reading is at a leaf when the CNN runs on every turn's root (19 Nov):
the leaf's depth plus 0 or 1 turn of CPU lag (one core: a run per ~1.6 moves, cadence.py).

Only numpy here: student.py, leaves.py and leaf_feats.py each import a different `train`."""
import numpy as np

DEPTHS = np.array([1, 2, 3, 5, 8, 11, 15, 20, 25, 30, 40])          # quantiles of the measured node depths
DEPTH_P = np.array([.04, .05, .07, .12, .14, .14, .14, .12, .08, .06, .04])
BINS = ((1, 1), (2, 2), (3, 3), (4, 6), (7, 9), (10, 12), (13, 17), (18, 22), (23, 27), (28, 34), (35, 45))
MAX_DEPTH = BINS[-1][1]


def depth_pmf():
    """P(depth = d), d = 0..MAX_DEPTH: each DEPTHS value's mass spread evenly over its bin."""
    p = np.zeros(MAX_DEPTH + 1)
    for (lo, hi), q in zip(BINS, DEPTH_P):
        p[lo:hi + 1] += q / (hi - lo + 1)
    return p / p.sum()


def stale_pmf():
    """P(reading age = k), k = 0..MAX_DEPTH + 1: depth plus a lag of 0 or 1 turn, equally likely."""
    p = np.append(depth_pmf(), 0.0)
    return 0.5 * p + 0.5 * np.concatenate([[0.0], p[:-1]])
