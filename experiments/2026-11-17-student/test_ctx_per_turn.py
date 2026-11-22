"""student.py --ctx-per-turn: the context is a stored (10-turn grid) one, as old as a leaf of the search is deep
(depths.depth_pmf, Tiago 19 Nov) plus 0-1 turn of CPU lag."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]

import depths  # noqa: E402
import student as ST  # noqa: E402


def test_per_turn_contexts_are_stored_and_as_old_as_the_leaves_are_deep():
    rng = np.random.default_rng(0)
    drifts = []
    for t in rng.integers(60, 1500, 20000):
        d, c = ST.per_turn_drift(int(t), rng)
        assert c in (0, 1) and (t - d - c) % 10 == 0
        drifts.append(d)
    assert len(drifts) >= 20000
    got = np.bincount(drifts, minlength=depths.MAX_DEPTH + 1) / len(drifts)
    target = depths.depth_pmf()
    assert 0.5 * np.abs(got - target).sum() < 0.12
    assert 9 <= np.median(drifts) <= 14 and np.quantile(drifts, 0.9) >= 25
