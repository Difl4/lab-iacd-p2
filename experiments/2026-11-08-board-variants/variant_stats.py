"""Per-game summary of generated games for the board-variant comparison.

    python variant_stats.py OUT.jsonl DIR [DIR ...]      # DIR = .../size64 etc.

Per game: board size, turns, searched moves, examples kept (budget >= 800), and per living rider every 10 turns:
collapse within 10 / 30 turns (Voronoi cells at t+k <= half of t, or dead); per rider: the region it was sealed
into (cells, at its first isolated turn) - a trap event when < 50.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from leafbench import voronoi  # noqa: E402

from agents.mcts.train.board import replay  # noqa: E402
from tron.optimized.fill import nb_region  # noqa: E402


def game(path, size):
    d = np.load(path)
    moves, iso, budgets, rider, final = d["moves"], d["isolated"], d["budgets"], d["rider"], d["final_ranks"]
    obstacles = d["obstacles"] if "obstacles" in d.files else None
    seed = int(Path(path).stem.split("_")[1])
    T, R = moves.shape
    cells, alive_at, sealed = {}, {}, {}
    first_iso = {i: int(np.argmax(iso[:, i])) for i in range(R) if iso[:, i].any()}
    for turn, board, heads, heading, alive in replay(seed, moves, size, obstacles):
        if turn % 10 == 0:
            owner = voronoi(board, heads, alive)[0]
            cells[turn] = np.array([(owner == i).sum() for i in range(R)])
            alive_at[turn] = alive.copy()
        for i, t in first_iso.items():
            if t == turn:
                sealed[i] = int(nb_region(board, int(heads[i, 0]), int(heads[i, 1])).sum())
    rows = {10: [0, 0], 30: [0, 0]}
    for t in sorted(cells):
        for k in (10, 30):
            if t + k not in cells:
                continue
            al = alive_at[t]
            if al.sum() < 2:
                continue
            for i in np.flatnonzero(al):
                rows[k][0] += 1
                rows[k][1] += int((not alive_at[t + k][i]) or cells[t + k][i] <= cells[t][i] / 2)
    kept = int(sum((budgets[rider] >= 800)))
    return dict(seed=seed, size=size, turns=int(T), searched=int(len(rider)), kept=kept,
                collapse10=rows[10], collapse30=rows[30], sealed=sorted(sealed.values()),
                weak_ranks=[float(final[i]) for i in range(R) if budgets[i] < 800],
                strong_ranks=[float(final[i]) for i in range(R) if budgets[i] >= 800])


def main():
    out = open(sys.argv[1], "w")
    for folder in sys.argv[2:]:
        size = int(Path(folder).name.replace("size", ""))
        for p in sorted(Path(folder).glob("seed_*.npz")):
            out.write(json.dumps(game(p, size)) + "\n")
            out.flush()
            print(p.name, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
