"""cutsize.py's sizes and strata on hand-made rows (pytest test_cutsize.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutsize import sizes_of, strata  # noqa: E402


def test_size_is_the_territory_and_reach_the_free_cells_the_rider_can_get_to():
    laid = np.full((6, 6), -1, np.int16)
    laid[3, :] = 0                                           # walls at rows 3 and 5 at turn 0: the top half is rows 0-2
    laid[5, :] = 0
    laid[1, 1] = 0                                           # the rider's head cell (laid at 0)
    vor = np.full((1, 6, 6), -1, np.int8)
    vor[0, :3] = 0                                           # the top half is rider 0's territory
    heads = np.zeros((1, 1, 2), np.int16)
    heads[0, 0] = (1, 1)
    g = dict(laid=laid, vor=vor, heads=heads)
    w = [dict(game=5, t=0, k=30, rider=0), dict(game=5, t=0, k=100, rider=0)]
    size, can = sizes_of(w, {5: g})
    assert list(size) == [18, 18]                            # three rows of six
    assert list(can) == [17, 17]                             # the top half's 18 cells less its own head cell


def test_strata_rank_within_each_size_bin():
    rng = np.random.default_rng(0)
    n = 400
    size = rng.integers(20, 1000, n)
    case = rng.random(n) < 0.3
    good = case + rng.normal(0, 0.3, n)                      # ranks the cases well whatever the size
    rows = [dict(k=30, case=bool(c), good=float(s)) for c, s in zip(case, good)]
    table = strata(rows, size, ["good"], bins=((20, 500), (500, 1000)), ks=(30,))
    assert set(table) == {(20, 500), (500, 1000)}
    for (lo, hi), per_k in table.items():
        assert per_k[30]["cases"] >= 10 and per_k[30]["good"] > 0.9
