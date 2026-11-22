"""The budget model for MCTS_BUDGET_MODEL (agents.mcts.play.budget_model) fitted to measure_budget.py's moves: log
iterations per tree, piecewise linear in the filled fraction (knots KNOTS) plus a coefficient per rider alive, least
squares; the residual's sd is the spread. Moves that did not search (iterations 0, the endgame fill) are left out.

    python fit_budget.py MEASURED.npz OUT.json
"""
import json
import sys

import numpy as np

KNOTS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])


def hats(f):
    """(n, len(KNOTS)) linear interpolation weights of the fractions f on KNOTS."""
    out = np.zeros((len(f), len(KNOTS)))
    i = np.clip(np.searchsorted(KNOTS, f) - 1, 0, len(KNOTS) - 2)
    w = (f - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i])
    out[np.arange(len(f)), i] = 1 - w
    out[np.arange(len(f)), i + 1] = w
    return out


def main():
    d = np.load(sys.argv[1])
    m = d["iters"] > 0
    f, alive, y = d["filled"][m] / 128 ** 2, d["alive"][m], np.log(d["iters"][m])
    x = np.column_stack([hats(f), alive])
    used = x[:, :-1].sum(0) > 0                                      # knots with data
    coef, *_ = np.linalg.lstsq(x[:, np.r_[used, True]], y, rcond=None)
    log_iters = np.full(len(KNOTS), np.nan)
    log_iters[used] = coef[:-1]
    last = np.flatnonzero(used).max()
    log_iters[~used] = log_iters[last]                               # beyond the data: flat
    resid = y - x[:, np.r_[used, True]] @ coef
    model = {"fill_knots": KNOTS.tolist(), "log_iters": log_iters.tolist(), "alive_coef": float(coef[-1]),
             "sd": float(resid.std(ddof=len(coef))), "scale": 1.0,
             "source": sys.argv[1], "moves": int(m.sum()), "no_search_moves": int((~m).sum())}
    json.dump(model, open(sys.argv[2], "w"), indent=1)
    print(f"{m.sum()} searched moves ({(~m).sum()} without search); spread sd {model['sd']:.3f}; "
          f"alive coef {model['alive_coef']:+.4f}")
    for k, v in zip(KNOTS, log_iters):
        print(f"  fill {k:.1f}: {np.exp(v + model['alive_coef'] * 16):8.0f} per tree at 16 alive, "
              f"{np.exp(v + model['alive_coef'] * 8):8.0f} at 8")
    g = d["game"][m]
    per_game = np.array([resid[g == k].mean() for k in np.unique(g)])
    print(f"  per-game mean residual sd {per_game.std(ddof=1):.3f} (a game-level part of the spread)")


if __name__ == "__main__":
    main()
