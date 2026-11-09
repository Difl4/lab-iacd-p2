"""Import every stored game into the archive (tron/archive.py): training games (agents/mcts/train/generate.py's
.npz), paired evaluations (tron.evaluate --out .json, with moves) and the staff's weekly transcripts.

    python data/import_games.py [--lab ~/lab-iacd-data]      # rerun any time: a game already stored is one row

Each game is replayed to find when each rider died (its later moves are zeroed, tron.archive.canonical_moves); for a
training game the replayed ranks must equal the ranks stored in its file, which checks starts and moves. Files
without moves (results only) are counted and skipped.
"""

import argparse
import datetime
import glob
import gzip
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tron import archive  # noqa: E402

LOOP = {"generator": "MCTS + the generation's best net, 800 iterations, 17 riders, 128²"}
ARM = {"generator": "net1, 17 riders, 128², 8 weak riders at 25–400 iterations, opponents within 7 moved by the net"}
TRAINING = [  # (source, folders under --lab, board size, settings)
    ("loop/pilot", ["pilot_desktop"], 128, {"generator": "MCTS without a net, 800 iterations, 17 riders, 128² (generation 0)"}),
    ("loop/gen_001", ["loop_gen1"], 128, LOOP),
    ("loop/gen_002", ["gen2_games"], 128, LOOP),
    ("board-variants/128", ["variants/size128", "from_desktop_import/variants/size128"], 128, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/96", ["variants/size96", "from_desktop_import/variants/size96"], 96, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/64", ["variants/size64", "from_desktop_import/variants/size64"], 64, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/built_open", ["obstacles/size128_built_open"], 128, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/built_almost", ["obstacles/size128_built_almost"], 128, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/built_closed", ["obstacles/size128_built_closed"], 128, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("board-variants/trails", ["obstacles/size128_trails"], 128, {"generator": "net2, 800 iterations, 8 weak riders"}),
    ("gen3-recipe/arm_A", ["exp/A", "exp_desktop/A"], 128, {**ARM, "search": "800 iterations on every strong move"}),
    ("gen3-recipe/arm_H1", ["exp/H1", "exp_desktop/H1"], 128, {**ARM, "search": "caps 0.4 200 1600 800"}),
    ("gen3-recipe/arm_H2", ["exp/H2", "exp_desktop/H2"], 128, {**ARM, "search": "caps 0.5 200 1600 800, later share 0.25"}),
    ("gen3-recipe/arm_H3", ["exp/H3", "exp_desktop/H3"], 128, {**ARM, "search": "caps 0.4 200 1600 800, full searches as 4 trees"}),
    ("gen3-recipe/arm_W", ["exp/W", "exp_desktop/W"], 128, {**ARM, "search": "800 iterations; 0-8 weak riders per game at 5-100"}),
]
PAIRED = [  # (source, files, what each play entry is)
    ("gen3-recipe/run1", ["{lab}/paired1/seed_*.json", "{lab}/from_desktop_import/paired1/seed_*.json"],
     {"play": "A", "play_b": "H1", "play_c": "H2", "play_d": "H3"}),
    ("gen3-recipe/run2", ["{lab}/paired2/seed_*.json", "{lab}/from_desktop_import/paired2/seed_*.json"], {"play": "A", "play_b": "AMIX", "play_c": "W", "play_d": "net1"}),
    ("gen3-recipe/run3", ["{lab}/paired3/seed_*.json", "{lab}/from_desktop_import/paired3/seed_*.json"], {"play": "net1", "play_b": "N1R", "play_c": "N1L"}),
    ("gen3-recipe/run4", ["{lab}/paired4/seed_*.json", "{lab}/from_desktop_import/paired4/seed_*.json"],
     {"play": "net1", "play_b": "N1R", "play_c": "N1L", "play_d": "N1LT"}),
]
WEEKLY = [("weekly/2026-11-09", "{repo}/experiments/2026-11-09-weekly-run1/proj2-transcripts-2026-11-09.zip")]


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


def import_training(rows, lab, counts):
    from experiments.gameview import budgets_of
    for source, folders, size, settings in TRAINING:
        for folder in folders:
            for f in sorted(glob.glob(str(lab / folder / "seed_*.npz"))):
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
                            "iterations": int(np.asarray(work, np.int64).sum()),
                            "settings": settings, "training_file": f"{folder}/{Path(f).name}"}
                    if "net" in d.files:
                        meta["net"] = Path(str(d["net"])).name
                    if "obstacle_kind" in d.files:
                        meta["layout"] = str(d["obstacle_kind"])
                starts = archive.starts_from_seed(seed, moves.shape[1], size)
                death, ranks = replay(size, starts, moves, obstacles)
                if not np.allclose(ranks, stored):
                    counts["ranks differ"] += 1
                    print(f"  ranks differ, skipped: {f}", file=sys.stderr)
                    continue
                archive.add(size, starts, archive.canonical_moves(moves, death), source, obstacles=obstacles, rows=rows, **meta)
                counts[source] += 1


def import_paired(rows, lab, counts):
    for source, patterns, names in PAIRED:
        for pattern in patterns:
            for f in sorted(glob.glob(pattern.format(repo=REPO, lab=lab))):
                opener = gzip.open if f.endswith(".gz") else open
                with opener(f, "rt") as fh:
                    g = json.load(fh)
                if "moves" not in g:
                    counts["no moves"] += 1
                    continue
                lineup = [e.split(":")[1] if e.startswith("agents.mcts.") else e.split(".")[1] for e in g["lineup"]]
                for seed, lines, res in zip(g["seeds"], g["moves"], g["results"]):
                    moves = np.array([[{"F": 0, "L": 1, "R": 2}.get(c, 0) for c in line] for line in lines], np.int8)
                    starts = archive.starts_from_seed(seed, len(g["lineup"]), g["size"])
                    death, _ = replay(g["size"], starts, moves)
                    archive.add(g["size"], starts, archive.canonical_moves(moves, death), source, rows=rows, seed=seed,
                                ranks=[float(r["rank"]) for r in res], seats=[names.get(x, x) for x in lineup],
                                date=day(f), stop_sealed=bool(g.get("stop_sealed")), code=g.get("code"),
                                settings={"time": "1 s per move, one core per seat", "nets": names})
                    counts[source] += 1


def import_weekly(rows, counts):
    sys.path.insert(0, str(REPO / "experiments" / "2026-11-09-weekly-run1"))
    from report import parse
    for source, path in WEEKLY:
        with zipfile.ZipFile(path.format(repo=REPO)) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".txt")):
                text = z.read(name).decode()
                g = parse(text)
                staff_seed = int(text.split("| seed ")[1].split()[0])
                starts = np.array([[g["rows"][t]["row"], g["rows"][t]["col"], g["rows"][t]["heading"]] for t in g["teams"]], np.int16)
                moves = np.array([[{"F": 0, "L": 1, "R": 2}.get(c, 0) for c in line] for line in g["moves"]], np.int8)
                death, _ = replay(g["size"], starts, moves)
                archive.add(g["size"], starts, archive.canonical_moves(moves, death), source, rows=rows, staff_seed=staff_seed,
                            game=g["game"], seats=g["teams"], ranks=[float(g["rows"][t]["rank"]) for t in g["teams"]],
                            date=source.split("/")[1], settings={"time": "1 s per move, the staff's server"})
                counts[source] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(Path.home() / "lab-iacd-data"), help="the folder with the stored games")
    a = ap.parse_args()
    lab = Path(a.lab).expanduser()
    rows = archive.index()
    before = len(rows)
    counts = Counter()
    import_training(rows, lab, counts)
    import_paired(rows, lab, counts)
    import_weekly(rows, counts)
    archive.save(rows)
    for k, v in sorted(counts.items()):
        print(f"{v:6d}  {k}")
    print(f"index: {len(rows)} games ({len(rows) - before} new)")


if __name__ == "__main__":
    main()
