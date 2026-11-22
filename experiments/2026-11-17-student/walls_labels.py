"""Wall labels for the root CNN (19 Nov, Tiago: the perimeter, not the area): for every cell of a stored game, how
the board ends up divided, from what the game did: each rider's sealing turn (the first turn nobody else can reach
its region, nb_isolated) by replay, then per cell

  OPEN    filled by a rider still in the open game (laid before its rider was sealed): the moving frontier
  rider r filled by rider r after it was sealed: r's final region
  DEAD    never filled by anyone
  START   filled at the start (the starting heads)

The class of a cell does not depend on the turn it is looked at from; at turn t only the cells still free are
targets (walls.py).

    python walls_labels.py OUT_DIR GAMES_DIR...     -> OUT_DIR/<game>.npz: cls (n, n) int8, sealed (R,) int32
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tron.optimized.fill import nb_isolated  # noqa: E402

OPEN, DEAD, START = -1, -2, -3          # >= 0: the rider whose final region the cell is


def sealing_turns(laid, heads, alive):
    """(R,) the first turn each rider is alone in its region (a large number when never)."""
    T, R = len(alive) - 1, alive.shape[1]
    sealed = np.full(R, 1 << 30, np.int64)
    for t in range(T + 1):
        live = [i for i in np.flatnonzero(alive[t]) if sealed[i] > t]
        if not live:
            continue
        b = ((laid >= 0) & (laid <= t)).astype(np.uint8)
        h = heads[t].astype(np.int32)
        a = alive[t].copy()
        for i in live:
            if nb_isolated(b, h, a, int(i)):
                sealed[i] = t
    return sealed


def labels(laid, who, heads, alive):
    sealed = sealing_turns(laid, heads, alive)
    w = np.where(laid >= 0, who, 0).astype(np.int64)
    cls = np.full(laid.shape, DEAD, np.int8)
    filled = laid > 0
    open_ = filled & (laid < sealed[w])
    cls[open_] = OPEN
    cls[filled & ~open_] = who[filled & ~open_]
    cls[laid == 0] = START
    return cls, sealed


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in sys.argv[2:]:
        for p in sorted(Path(d).glob("*.npz")):
            dest = out / p.name
            if dest.exists():
                continue
            g = np.load(p)
            cls, sealed = labels(g["laid"], g["who"], g["heads"], g["alive"])
            np.savez_compressed(dest, cls=cls, sealed=sealed.astype(np.int32))
            n += 1
            if n % 50 == 0:
                print(n, "games", flush=True)
    print("DONE", n)


if __name__ == "__main__":
    main()
