"""The space a rider keeps: for every rider of a game, when it was sealed off, how many cells its region had then,
and its territory (cells it reaches strictly first) at turn EARLY. kept = region at sealing / territory at EARLY,
for riders sealed after EARLY: how much of what it reached first in the opening it still had when it was walled in.

    python stats.py staff                 # the staff's tournament games in data/games, per team
    python stats.py arena results/        # this experiment's arena games, per seat label

Games are replayed with tron.standard.rules.step; sealing is tron.optimized.fill.nb_isolated, the same test the
agent uses to stop searching and the arena (tron.evaluate --stop-sealed) uses to hand a rider to the solver.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tron import archive  # noqa: E402
from tron.engine import TronGame  # noqa: E402
from tron.encoding import from_game  # noqa: E402
from tron.optimized.features import nb_territory  # noqa: E402
from tron.optimized.fill import nb_isolated, nb_region  # noqa: E402
from tron.standard.rules import step  # noqa: E402

EARLY = 200
CODES = {"F": 0, "L": 1, "R": 2}


def riders(board, heads, heading, moves):
    """Per rider: (sealed turn, region cells then, territory at EARLY), replaying `moves` (turns, riders) from the
    position given (changed in place). None where it never happened (died in contact; the game ended first)."""
    R = len(heads)
    alive = np.ones(R, np.bool_)
    death = np.full(R, -1, np.int32)
    sealed, cells, early = [None] * R, [None] * R, [None] * R
    turn = 0
    for t in range(len(moves)):
        turn = step(board, heads, heading, alive, death, turn, np.asarray(moves[t], np.int32))
        if turn == EARLY:
            counts = nb_territory(board, heads, alive)
            early = [int(counts[i]) if alive[i] else None for i in range(R)]
        for i in range(R):
            if alive[i] and sealed[i] is None and nb_isolated(board, heads, alive, i):
                sealed[i] = turn
                cells[i] = int(nb_region(board, heads[i, 0], heads[i, 1]).sum())
        if alive.sum() <= 1:
            break
    return [{"sealed": sealed[i], "cells": cells[i], "early": early[i]} for i in range(R)]


def staff_games():
    """(label per seat, rank per seat, per-rider stats) for every staff game in the archive."""
    for row in archive.query():
        if not row["source"].startswith("weekly/"):
            continue
        g = archive.load(row["id"])
        starts = g["starts"]
        n = int(g["size"])
        board = np.zeros((n, n), np.uint8)
        heads = starts[:, :2].astype(np.int32).copy()
        heading = starts[:, 2].astype(np.int8).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        yield row["source"][len("weekly/"):], row["seats"], row["ranks"], riders(board, heads, heading, g["moves"])


def arena_games(folder):
    """The same for this experiment's games (tron.evaluate files, one game each, moves as tron.record strings).
    A seat is labelled by its entry (play, play_b, ...) or agent folder."""
    for path in sorted(Path(folder).rglob("seed_*.json")):
        d = json.loads(path.read_text())
        labels = [label(s) for s in d["lineup"]]
        seed, res, moves = d["seeds"][0], d["results"][0], d["moves"][0]
        board, heads, heading, alive, _ = from_game(TronGame(len(labels), d["size"], seed=seed))
        turns = [[CODES.get(ch, 0) for ch in line] for line in moves]
        yield str(seed), labels, [r["rank"] for r in res], riders(board, heads, heading, turns)


def label(spec):
    module, _, function = spec.partition(":")
    return function if module == "agents.mcts.play" else module.split(".")[1]


def table(games, lead):
    """Per label: games, mean rank, medians of the territory at EARLY, the sealing turn, the region then, kept."""
    by = defaultdict(list)
    for _, labels, ranks, stats in games:
        for who, rank, s in zip(labels, ranks, stats):
            by[who].append(dict(s, rank=rank))
    rows = []
    for who, xs in by.items():
        kept = [x["cells"] / x["early"] for x in xs if x["sealed"] and x["early"] and x["sealed"] > EARLY]
        med = lambda k: st.median([x[k] for x in xs if x[k] is not None]) if any(x[k] is not None for x in xs) else float("nan")
        rows.append((st.mean(x["rank"] for x in xs), who, len(xs), med("early"), med("sealed"), med("cells"),
                     st.median(kept) if kept else float("nan"), len(kept)))
    print(f"{lead:<28}{'riders':>7}{'rank':>7}{'terr@' + str(EARLY):>10}{'sealed at':>11}{'region':>8}{'kept':>7}{'(n)':>5}")
    for rank, who, n, early, sealed, cells, kept, nk in sorted(rows):
        print(f"{who:<28}{n:>7}{rank:>7.2f}{early:>10.0f}{sealed:>11.0f}{cells:>8.0f}{kept:>7.2f}{nk:>5}")
    return by


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "staff"
    if what == "staff":
        games = list(staff_games())
        days = sorted({d for d, *_ in games})
        print(f"{len(games)} staff games, days {', '.join(days)}\n")
        for chosen in (days, [d for d in days if d >= "2026-11-11"]):
            print(f"days {chosen[0]} to {chosen[-1]} ({sum(d in chosen for d, *_ in games)} games)")
            table([g for g in games if g[0] in chosen], "team")
            print()
    else:
        table(list(arena_games(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "results")), "seat")


if __name__ == "__main__":
    main()
