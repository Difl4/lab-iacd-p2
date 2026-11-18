"""How tight is nb_usable on small boards? Replays stored self-play games; at every rider's sealing compares the
cells our filler fills (game.fill_length, what the games use) with nb_usable (what the search uses), and counts the
games whose final places would change if the bound replaced the filler.

    python check_fill.py DIR [DIR ...]
"""
import sys
from pathlib import Path

import numpy as np

import game as G

gaps, fills, changed, games = [], [], 0, 0
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f)
        n, s = int(z["size"]), z["start"]
        R = len(s)
        board = np.zeros((n, n), np.uint8)
        heads, heading = s[:, :2].astype(np.int32).copy(), s[:, 2].astype(np.int8).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        alive, death = np.ones(R, np.bool_), np.full(R, -1, np.int32)
        sealed, fixed, turn = np.zeros(R, np.bool_), np.full(R, -1, np.int32), 0
        bound = np.full(R, -1, np.int32)
        for t in range(len(z["moves"])):
            turn = G.step_active(board, heads, heading, alive, sealed, death, turn, z["moves"][t].astype(np.int32))
            before = sealed.copy()
            G.seal(board, heads, heading, alive, sealed, fixed, turn, True)
            for i in np.flatnonzero(sealed & ~before):
                u = G.nb_usable(board, heads[i, 0], heads[i, 1])
                cells = fixed[i] - turn - 1
                gaps.append(u - cells); fills.append(cells)
                bound[i] = turn + u + 1
        dt = G.final_death(alive, sealed, death, fixed)
        db = dt.copy(); db[sealed] = bound[sealed]
        allr = np.ones(R, np.bool_)
        changed += not np.allclose(G.places(dt, allr), G.places(db, allr))
        games += 1
gaps, fills = np.array(gaps), np.array(fills)
print(f"{games} games, {len(gaps)} sealings; filler cells mean {fills.mean():.1f} (max {fills.max()})")
print(f"bound - filler: exact {np.mean(gaps == 0):.3f}, mean {gaps.mean():.2f} cells, "
      f"{gaps.sum() / max(1, (fills + gaps).sum()):.4f} of the bound's cells; worst {gaps.max()}; negative {np.sum(gaps < 0)}")
print(f"games whose final places change with the bound instead of the filler: {changed} of {games}")
