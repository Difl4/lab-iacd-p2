"""Value targets of the student (the fast in-tree net) from what actually happened in a stored game, at a horizon.

A rider's place among the riders alive at turn t, judged at turn t + h: who survives longer up to t + h, and among
those still alive then, who holds more cells of the Voronoi map at t + h (stored every 10 turns, so t + h is rounded
down to a multiple of 10 for the cells). 1 = best of them, 0 = worst, ties share (the scale of the final place,
`samples.py`'s value). Early in a game the final place is noise (Spearman of territory with it ~0 before turn 100,
plan 2026-11-12); a horizon of 100 or 300 turns is what a search's leaf can still tell.
"""
import numpy as np

HORIZONS = (100, 300)


def death_turns(alive):
    """(R,) the first turn each rider is no longer alive; len(alive) for a rider alive at the end."""
    T1, R = alive.shape
    dead = ~alive
    return np.where(dead.any(0), dead.argmax(0), T1)


def place_at(alive, vor, death, t, h):
    """(R,) every rider's place among those alive at t, judged at t + h (nan for riders not alive at t)."""
    T = len(alive) - 1
    th = min(t + h, T)
    al = alive[t]
    survived = np.minimum(death, th + 1).astype(np.float64)
    o = vor[min(th // 10, len(vor) - 1)].ravel()
    cells = np.bincount(o[o >= 0], minlength=alive.shape[1])[: alive.shape[1]].astype(np.float64)
    key = survived * 1e6 + np.where(alive[th], cells, 0)
    out = np.full(alive.shape[1], np.nan)
    idx = np.flatnonzero(al)
    if len(idx) < 2:
        out[idx] = 0.5
        return out
    k = key[idx]
    better = (k[None, :] < k[:, None]).sum(1) + 0.5 * ((k[None, :] == k[:, None]).sum(1) - 1)
    out[idx] = better / (len(idx) - 1)
    return out
