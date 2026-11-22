"""leaf_feats.py's staleness: roots on the grid, and the realised distribution close to the per-turn CNN's target."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]

import leaf_feats as LF  # noqa: E402


def test_stale_roots_on_the_grid_and_matching_the_target():
    turns = np.random.default_rng(1).integers(0, 1200, 60000)
    k = LF.draw_stale(turns, np.random.default_rng(2))
    assert len(k) == len(turns) >= 50000
    assert ((turns - k) % LF.GRID == 0).all() and (k >= 0).all() and (k <= turns).all()
    late = turns >= 50
    got = np.bincount(k[late], minlength=47)[:47] / late.sum()
    target = LF.stale_pmf()
    assert 0.5 * np.abs(got - target).sum() < 0.1                     # total variation (measured 0.071)
    med = lambda p: int(np.searchsorted(np.cumsum(p), 0.5))  # noqa: E731
    p90 = lambda p: int(np.searchsorted(np.cumsum(p), 0.9))  # noqa: E731
    assert abs(med(got) - med(target)) <= 2 and abs(p90(got) - p90(target)) <= 2
    assert k[turns == 0].max(initial=0) == 0
