"""linegate.py's scores on hand-made maps (pytest test_linegate.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linegate import line_auc  # noqa: E402


def test_line_cells_ranked_first_among_the_candidates_score_one():
    score = np.zeros((4, 4))
    line = np.zeros((4, 4), np.bool_)
    line[1, 1] = line[1, 2] = True
    candidates = np.ones((4, 4), np.bool_)
    candidates[0] = False                                   # a filled row: never a candidate, whatever its score
    score[0] = 9.0
    score[1, 1], score[1, 2] = 5.0, 4.0
    assert line_auc(score, line, candidates) == pytest.approx(1.0)
    score[3, 3] = 6.0                                       # one free cell above both: 2 of the 2 x 10 pairs lost
    assert line_auc(score, line, candidates) == pytest.approx(1 - 2 / 20)
    assert np.isnan(line_auc(score, np.zeros((4, 4), np.bool_), candidates))   # no line cell among the candidates
