"""Add games to the archive (tron/archive.py). Three kinds, each with a source name and the folders or files to read:

    python data/import_games.py training loop/gen_003 --size 128 FOLDER... [--note "how they were generated"]
    python data/import_games.py paired gen3-recipe/run4 FILE... --nets play=net1 play_b=N1R play_c=N1L play_d=N1LT
    python data/import_games.py transcripts weekly/2026-11-16 proj2-transcripts-2026-11-16.zip

training: agents/mcts/train/generate.py's .npz files (seed_*.npz in each FOLDER); paired: tron.evaluate --out files
with moves (.json or .json.gz), --nets naming what each play entry was; transcripts: the staff's zip of game
transcripts. A game already stored keeps its row (a copy from another place is listed in "also"), so rerunning is safe.

Each game is replayed to find when each rider died (its later moves are zeroed, tron.archive.canonical_moves); for a
training game the replayed ranks must equal the ranks stored in its file, which checks starts and moves.
"""

import argparse
import datetime
import glob
import gzip
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tron import archive  # noqa: E402

def replay(size, starts, moves, obstacles=None):
    """Death turn of each rider (-1 = alive at the end) and the engine's ranks, replaying from explicit starts."""
    from tron.optimized.rules import nb_ranks, nb_step
    board = np.zeros((size, size), np.uint8)
    if obstacles is not None:
        board |= np.asarray(obstacles).astype(np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(starts), np.bool_)
    death = np.full(len(starts), -1, np.int32)
    turn = 0
    for row in np.asarray(moves, np.int32):
        if alive.sum() <= 1:
            break
        turn = nb_step(board, heads, heading, alive, death, turn, row)
    return death, nb_ranks(alive, death)


def day(path):
    return datetime.date.fromtimestamp(Path(path).stat().st_mtime).isoformat()


def import_training(rows, source, folders, size, note, counts):
    from experiments.gameview import budgets_of
    for folder in folders:
        for f in sorted(glob.glob(str(Path(folder) / "seed_*.npz"))):
            with np.load(f) as d:
                if "moves" not in d.files:
                    counts["no moves"] += 1
                    continue
                seed = int(Path(f).stem.split("_")[1])
                moves = d["moves"].astype(np.int8)
                obstacles = d["obstacles"].astype(bool) if "obstacles" in d.files else None
                stored = d["final_ranks"].astype(float)
                work = d["iterations"] if "iterations" in d.files else d["visits"].sum(axis=1)
                meta = {"seed": seed, "ranks": stored.tolist(), "budgets": budgets_of(d), "date": day(f),
                        "iterations": int(np.asarray(work, np.int64).sum())}
                if note:
                    meta["settings"] = note
                if "net" in d.files:
                    meta["net"] = Path(str(d["net"])).name
                if "obstacle_kind" in d.files:
                    meta["layout"] = str(d["obstacle_kind"])
            starts = archive.starts_from_seed(seed, moves.shape[1], size)
            death, ranks = replay(size, starts, moves, obstacles)
            if not np.allclose(ranks, stored):
                counts["ranks differ (skipped)"] += 1
                print(f"  ranks differ, skipped: {f}", file=sys.stderr)
                continue
            archive.add(size, starts, archive.canonical_moves(moves, death), source, obstacles=obstacles, rows=rows, **meta)
            counts[source] += 1


def seat_name(entry):
    """A lineup entry's name: the function for the MCTS, module:function for an experiment's seats (one module,
    several functions, one of them often play like main's), the agent's folder otherwise."""
    if entry.startswith("agents.mcts."):
        return entry.split(":")[1]
    if entry.startswith("experiments."):
        return entry.split(".", 2)[2]
    return entry.split(".")[1]


def import_paired(rows, source, files, names, note, counts):
    for f in files:
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            g = json.load(fh)
        if "moves" not in g:
            counts["no moves"] += 1
            continue
        lineup = [seat_name(e) for e in g["lineup"]]
        for seed, lines, res in zip(g["seeds"], g["moves"], g["results"]):
            moves = np.array([[{"F": 0, "L": 1, "R": 2}.get(c, 0) for c in line] for line in lines], np.int8)
            starts = archive.starts_from_seed(seed, len(g["lineup"]), g["size"])
            death, _ = replay(g["size"], starts, moves)
            archive.add(g["size"], starts, archive.canonical_moves(moves, death), source, rows=rows, seed=seed,
                        ranks=[float(r["rank"]) for r in res], seats=[names.get(x, x) for x in lineup],
                        date=day(f), stop_sealed=bool(g.get("stop_sealed")), code=g.get("code"),
                        settings=note or "1 s per move, one core per seat", nets=names)
            counts[source] += 1


HEADING = {"N": 0, "E": 1, "S": 2, "W": 3}
MOVE = {"forward": 0, "left": 1, "right": 2}


def parse_transcript(text):
    """The staff's transcript: game number, board size, the teams in the table's order, their starts (row, col,
    heading), ranks, max move times, and the moves (turn x seat, F/L/R = 0/1/2; a turn a team has no line for is
    forward: it was dead). Two formats: until 10 Nov each result row ended "x,y H end"; from 11 Nov the territory and
    start columns are gone and a START section lists "team x,y H" ((0,0) top-left, x rightwards = col, y down = row)."""
    head = re.search(r"TRON game (\d+) \| seed (\d+) \| (\d+)x\d+", text)
    teams, ranks, max_ms, starts = [], [], [], {}
    for m in re.finditer(r"^\w/\w\s+(\S+)\s+([\d.]+)\s+(\d+)(?:\s+\d+)?\s+([\d.]+)\s+([\d.]+)\s+\d+\s+\d+\s+(?:(\d+),(\d+) ([NESW])\s+)?(.*)$",
                         text, re.M):
        teams.append(m.group(1))
        ranks.append(float(m.group(2)))
        max_ms.append(float(m.group(5)))
        if m.group(6):
            starts[m.group(1)] = (int(m.group(7)), int(m.group(6)), HEADING[m.group(8)])
    if "START:" in text:
        for m in re.finditer(r"^\s+(\S+)\s+(\d+),(\d+) ([NESW])\s*$", text.split("START:")[1].split("MOVES:")[0], re.M):
            starts[m.group(1)] = (int(m.group(3)), int(m.group(2)), HEADING[m.group(4)])
    missing = [t for t in teams if t not in starts]
    if missing:
        raise ValueError(f"no start position for {missing}")
    moves = {}
    for m in re.finditer(r"^\s*(\d+) (\S+)\s+(forward|left|right)\s+([\d.]+)", text.split("MOVES:")[1], re.M):
        moves.setdefault(int(m.group(1)), {})[m.group(2)] = MOVE[m.group(3)]
    turns = max(moves)
    return dict(game=int(head.group(1)), seed=int(head.group(2)), size=int(head.group(3)), teams=teams,
                starts=np.array([starts[t] for t in teams], np.int16), ranks=ranks, max_ms=max_ms,
                moves=np.array([[moves.get(t, {}).get(team, 0) for team in teams] for t in range(1, turns + 1)], np.int8))


def import_transcripts(rows, source, zips, counts):
    for path in zips:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".txt")):
                g = parse_transcript(z.read(name).decode())
                death, _ = replay(g["size"], g["starts"], g["moves"])
                archive.add(g["size"], g["starts"], archive.canonical_moves(g["moves"], death), source, rows=rows,
                            staff_seed=g["seed"], game=g["game"], seats=g["teams"], ranks=g["ranks"],
                            date=day(path), settings="1 s per move, the staff's server")
                counts[source] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    t = sub.add_parser("training", help="generate.py's .npz games")
    t.add_argument("source")
    t.add_argument("folders", nargs="+")
    t.add_argument("--size", type=int, required=True)
    t.add_argument("--note", default="", help="how the games were generated, stored with each row")
    p = sub.add_parser("paired", help="tron.evaluate --out files with moves")
    p.add_argument("source")
    p.add_argument("files", nargs="+")
    p.add_argument("--nets", nargs="*", default=[], help="entry=NAME, e.g. play=A play_b=H1")
    p.add_argument("--note", default="")
    w = sub.add_parser("transcripts", help="the staff's zip of transcripts")
    w.add_argument("source")
    w.add_argument("zips", nargs="+")
    a = ap.parse_args()
    rows = archive.index()
    before = len(rows)
    counts = Counter()
    if a.kind == "training":
        import_training(rows, a.source, a.folders, a.size, a.note, counts)
    elif a.kind == "paired":
        import_paired(rows, a.source, a.files, dict(x.split("=", 1) for x in a.nets), a.note, counts)
    else:
        import_transcripts(rows, a.source, a.zips, counts)
    archive.save(rows)
    for k, v in sorted(counts.items()):
        print(f"{v:6d}  {k}")
    print(f"index: {len(rows)} games ({len(rows) - before} new)")


if __name__ == "__main__":
    main()
