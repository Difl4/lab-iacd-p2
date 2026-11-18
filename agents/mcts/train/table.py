"""The simulated opponents' straight-on table, fitted on generated games (experiments/2026-11-12-opponent-model).

    python -m agents.mcts.train.table data/loop/gen_003/games --out straight.json [--wall-blind blind.json]

P(keep straight | previous move, free moves, free cells ahead before a wall) of the riders of the generator's
shards (generate.py), counted only while a rider still searched: once it is alone in its region it fills, which
is another habit and nobody's search needs it. A cell with few decisions is pulled to its previous move's rate.
The loop refits it every generation (loop.py, "straight": "refit"), so the search's picture of the other riders
follows the riders the last net made.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from agents.mcts.standard import wall_ahead, wall_bucket
from tron.encoding import DC, DR, TURN, from_game
from tron.engine import TronGame
from tron.optimized.rules import nb_step

STRENGTH = 20.0     # decisions a cell's previous-move rate is worth against the cell's own


def game_counts(shard):
    """[previous move, free moves - 2, wall bucket] -> (decisions, straights) of one shard's riders, replayed."""
    d = np.load(shard)
    seed = int(d["seed"]) if "seed" in d.files else int(re.search(r"seed_(\d+)", Path(shard).name).group(1))
    moves, isolated = d["moves"].astype(np.int32), d["isolated"]
    board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=d["obstacles"].shape[0],
                                                             seed=seed))
    board |= d["obstacles"]
    n = board.shape[0]
    counts = np.zeros((2, 2, 5, 2), np.int64)
    prev = np.zeros(moves.shape[1], np.int64)
    for turn in range(len(moves)):
        for i in np.flatnonzero(alive):
            free = [board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                          (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)]
            if isolated[turn, i] or not free[0] or sum(free) < 2:
                continue
            cell = counts[prev[i], sum(free) - 2, wall_bucket(wall_ahead(board, heads[i, 0], heads[i, 1], heading[i]))]
            cell += (1, moves[turn, i] == 0)
        prev[:] = moves[turn] != 0
        nb_step(board, heads, heading, alive, death, turn, moves[turn])
    return counts


def fit(counts):
    """The (2, 2, 5) table of P(straight) from summed game_counts."""
    seen, straight = counts[..., 0].astype(float), counts[..., 1].astype(float)
    rate = (straight.sum(axis=(1, 2)) + 1) / (seen.sum(axis=(1, 2)) + 2)
    return (straight + STRENGTH * rate[:, None, None]) / (seen + STRENGTH)


def wall_blind(table):
    """The table with every wall distance at its open-road rate (9 or more free cells): riders that do not turn
    away as a wall comes near, so the search sees gaps being closed."""
    return np.repeat(np.asarray(table)[..., -1:], 5, axis=-1)


def write(table, path, **about):
    """The table as play.straight and generate read it: "table" maps "previous move,free moves,wall bucket" to P."""
    cells = {f"{p},{f + 2},{b + 1}": float(table[p, f, b]) for p in range(2) for f in range(2) for b in range(5)}
    Path(path).write_text(json.dumps(dict(about, key="prev(0 straight,1 turned),free moves,wall bucket -> P(straight)",
                                          table=cells), indent=1))


def fit_folders(folders):
    """(table, decisions counted, games) of every shard in `folders`."""
    shards = sorted(f for folder in folders for f in Path(folder).glob("seed_*.npz"))
    if not shards:
        raise ValueError(f"no games to fit a table on in {[str(f) for f in folders]}")
    counts = sum(game_counts(s) for s in shards)
    return fit(counts), int(counts[..., 0].sum()), len(shards)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall-blind", help="also write the wall-blind table here")
    a = ap.parse_args()
    table, decisions, games = fit_folders(a.folders)
    write(table, a.out, sources=a.folders, decisions=decisions, games=games, open_only=True)
    if a.wall_blind:
        write(wall_blind(table), a.wall_blind, sources=a.folders, decisions=decisions, games=games, open_only=True,
              wall_blind=True)
    print(f"{decisions} decisions of {games} games -> {a.out}")


if __name__ == "__main__":
    main()
