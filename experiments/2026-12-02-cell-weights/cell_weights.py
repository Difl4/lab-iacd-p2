"""The weighted leaf's tables (optimized.nb_weighted_counts), from a few parameters learned by play rather than set by
intuition (experiments/2026-12-02-cell-weights). For a cell whose nearest rider is d1 away and nearest other rider
d2 = d1 + m away, with phase = the share of the board already filled:

    alpha = clip(a0 + a1 * phase, 0, 1)      how much of a contested cell its second rider keeps
    beta = exp(lb)                            how fast a margin makes the cell its nearest rider's
    kappa = max(k, 0) / 100                   how much distance discounts a cell

    nearest:  (1 - alpha * exp(-beta * m / d1)) * exp(-kappa * d1)
    second:   alpha * exp(-beta * m / d1) * exp(-kappa * d1)
    a tie (m = 0): alpha / 2 * exp(-kappa * d1) each;  a cell no other rider reaches: exp(-kappa * d1)

START = (0, 0, 1, 0) counts exactly the territory leaf's cells (alpha 0, kappa 0). The parameters are read at every
call from MCTS_CELL_THETA (a JSON list), so an experiment can change them between games.
"""
import json
import os

import numpy as np

START = (0.0, 0.0, 1.0, 0.0)
T = 256


def theta():
    raw = os.environ.get("MCTS_CELL_THETA")
    return tuple(json.loads(raw)) if raw else START


def tables(params, phase):
    """(w0, w1, w2) float64: w0[d1], w1[d1, m], w2[d1, m] for d1, m < T."""
    a0, a1, lb, k = params
    alpha = min(1.0, max(0.0, a0 + a1 * phase))
    beta, kappa = float(np.exp(lb)), max(k, 0.0) / 100.0
    d = np.arange(T, dtype=np.float64)
    disc = np.exp(-kappa * d)
    share = alpha * np.exp(-beta * d[None, :] / np.maximum(d[:, None], 1.0))      # [d1, m]
    w1 = (1.0 - share) * disc[:, None]
    w2 = share * disc[:, None]
    w1[:, 0] = w2[:, 0] = alpha / 2.0 * disc
    return disc.copy(), np.ascontiguousarray(w1), np.ascontiguousarray(w2)
