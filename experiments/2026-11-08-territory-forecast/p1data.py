"""Territory-forecast data: one npz per stored game, enough to build any owner-map target later.

    python p1data.py OUT_DIR --loop DIR [DIR ...] --open FILE_OR_DIR [...]

Per game (fixed frame = the board's own coordinates, all riders at once):
  vor    (K, n, n) int8   Voronoi owner every 10 turns (turn 10k, before that turn's moves): rider, -2 tie, -1 none
  laid   (n, n) int16     turn a cell became trail (0 = start), -1 never
  who    (n, n) int8      rider whose trail it is, -1 never
  heads  (T+1, R, 2) int16, heading (T+1, R) int8, alive (T+1, R) bool   state before every turn (T+1 = final)
  final  (R,) float       final rank (1 best), as stored; ranks_check = recomputed from the replay
  source 'loop' | 'open', seed, agents (open games: the seat's agent)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from leafbench import voronoi  # noqa: E402

from tron.encoding import from_game  # noqa: E402
from tron.engine import TronGame  # noqa: E402
from tron.optimized.rules import nb_ranks, nb_step  # noqa: E402

CODE = {"F": 0, "L": 1, "R": 2, "?": 0, "-": 0}


def loop_games(dirs):
    for p in sorted(q for d in dirs for q in Path(d).glob("seed_*.npz")):
        with np.load(p) as d:
            yield "loop", int(p.stem.split("_")[1]), d["moves"].astype(np.int32), d["final_ranks"].astype(float), []


def open_games(paths):
    files = sorted(q for p in paths for q in (Path(p).glob("*.json") if Path(p).is_dir() else [Path(p)]))
    for f in files:
        d = json.loads(f.read_text())
        for seed, res, mv in zip(d["seeds"], d["results"], d["moves"]):
            if mv is None:
                continue
            moves = np.array([[CODE[c] for c in row] for row in mv], np.int32)
            yield "open", int(seed), moves, np.array([s["rank"] for s in res], float), list(d["lineup"])


def build(seed, moves, size=128):
    T, R = moves.shape
    board, heads, heading, alive, death = from_game(TronGame(n_riders=R, size=size, seed=seed))
    laid = np.full((size, size), -1, np.int16)
    who = np.full((size, size), -1, np.int8)
    for i in range(R):
        laid[heads[i, 0], heads[i, 1]] = 0
        who[heads[i, 0], heads[i, 1]] = i
    H = np.zeros((T + 1, R, 2), np.int16)
    D = np.zeros((T + 1, R), np.int8)
    A = np.zeros((T + 1, R), np.bool_)
    vor = []
    turn = 0
    for t in range(T + 1):
        H[t], D[t], A[t] = heads, heading, alive
        if t % 10 == 0:
            vor.append(voronoi(board, heads, alive)[0].astype(np.int8))
        if t == T:
            break
        was = alive.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, moves[t])
        for i in range(R):
            if was[i] and laid[heads[i, 0], heads[i, 1]] < 0:
                laid[heads[i, 0], heads[i, 1]] = turn
                who[heads[i, 0], heads[i, 1]] = i
    assert (laid >= 0).sum() == int(board.sum()), "every trail cell accounted for"
    return dict(vor=np.stack(vor), laid=laid, who=who, heads=H, heading=D, alive=A,
                ranks_check=nb_ranks(alive, death))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--loop", nargs="*", default=[])
    ap.add_argument("--open", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for k, (source, seed, moves, final, agents) in enumerate([*loop_games(a.loop), *open_games(a.open)]):
        path = out / f"{source}_{seed}.npz"
        if path.exists():
            continue
        g = build(seed, moves)
        ok = np.allclose(g["ranks_check"], final)
        bad += not ok
        np.savez_compressed(path, final=final, source=source, seed=seed, agents=np.array(agents), **g)
        print(f"{k + 1} {path.name} turns {moves.shape[0]} ranks_match {ok}", file=sys.stderr, flush=True)
    print(f"rank mismatches: {bad}", file=sys.stderr)


if __name__ == "__main__":
    main()
