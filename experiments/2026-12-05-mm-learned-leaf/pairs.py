"""Sibling leaves for comparison training (Tesauro 1989): for positions of dataset.py's games, the position after each
of our safe moves (the opponents playing their first safe move), and how a deeper search ranks those moves.

    python pairs.py results/data_d1.npz results/games_d1.jsonl --out results/pairs_d2.npz [--depth 2] [--n 300]
    python pairs.py ... --teacher results/nets/c1.npz --out results/pairs_c1.npz     # the net's own search (RL)

Per position, for each of our three moves: the BASIC numbers of that child (agents.mcts.value.value_features, as the
leaf sees them; the child is one full round on, every opponent moving as mm_brs_fast assumes when not replying), and
the move's exact BRS value `depth` rounds deep from the position (every reply of every opponent, alpha-beta only
inside each move's subtree, so the three values are exact, not bounds). The teacher's leaf is territory
(mm_brs_fast) unless --teacher names a weights file (mm_brs_value with those weights: bootstrapping from the net's own
deeper search). The file says which scale its values are on ("cells" for territory, "place" for a net). A move into a wall is not a sibling (valid False): the search scores our death itself, never the net.
Positions where we are sealed off are skipped (the fill plays them). Only the first --n games' positions are used.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ["NUMBA_NUM_THREADS"] = "1"


def init(depth, teacher):
    global DEPTH, TEACHER
    DEPTH, TEACHER = depth, teacher
    if teacher:
        os.environ["MM_VALUE"] = teacher


def teacher():
    """The teacher's search module and weights (mm_brs_value with --teacher's net, else mm_brs_fast)."""
    if TEACHER:
        from agents.mm_brs_value import search as s
        return s, s.WEIGHTS
    from agents.mm_brs_fast import search as s
    return s, None


def move_values(s, weights, board, all_heads, heading, all_alive, R, depth, moves, undo):
    """Exact BRS value of each of our three moves, `depth` rounds deep: the opponents' node of agents/mm_brs_fast's
    _max_node for each move, with a full window, each child searched by the compiled _max_node (no memory). In Python:
    a compiled function calling a cached _max_node fails to link when the cache is loaded."""
    from tron.optimized.rules import nb_step_undoable, nb_undo_step
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = moves[depth]
    rec = undo[depth]
    extra = () if weights is None else (weights,)
    out = np.empty(3)
    for my_move in range(3):
        mv[0] = my_move
        living = [i for i in range(1, R) if alive[i]]
        for i in range(1, R):
            mv[i] = s._safe_move(board, heads, heading, i) if alive[i] else 0
        v = np.inf
        for branch in range(3 * len(living)):
            who = living[branch // 3]
            keep = mv[who]
            mv[who] = branch % 3
            nb_step_undoable(board, heads, heading, alive, mv, rec)
            x = s._max_node(board, all_heads, heading, all_alive, R, depth - 1, -np.inf, v, -1, s._child, s._best,
                            s._ctl, moves, undo, np.inf, *extra)
            nb_undo_step(board, heads, heading, alive, rec)
            mv[who] = keep
            v = min(v, x)
        out[my_move] = v
    return out


def label_game(args):
    g, wanted, every = args
    from dataset import positions
    from agents.mcts.value import BASIC, value_features
    from agents.mm_paranoid.search import first_safe_move, nearest_opponents
    from tron.encoding import DC, DR, TURN
    from tron.optimized.fill import nb_isolated
    from tron.optimized.rules import nb_step
    from tron.standard.rules import UNDO_COLUMNS
    s, weights = teacher()
    rows = []
    for turn, me, board, heads, heading, alive in positions(g, every):
        if (turn, me) not in wanted:
            continue
        heads = heads.astype(np.int32)
        if nb_isolated(board, heads, alive, me):
            continue
        n = board.shape[0]
        team = nearest_opponents(heads, alive, me, n, len(alive))
        riders = [me, *team]
        others = [i for i in range(len(alive)) if alive[i] and i not in riders]
        R = len(riders)
        all_heads = np.concatenate((heads[riders], heads[others])).astype(np.int32)
        all_alive = np.ones(len(all_heads), np.bool_)
        mvs = np.zeros((DEPTH + 1, R), np.int64)
        undo = np.empty((DEPTH + 1, R, UNDO_COLUMNS), np.int32)
        s.clear()
        values = move_values(s, weights, board.copy(), all_heads, heading[riders].astype(np.int8), all_alive, R,
                             DEPTH, mvs, undo)
        feats = np.zeros((3, BASIC), np.float32)
        valid = np.zeros(3, bool)
        safe = [first_safe_move(board, heads, heading, i) for i in range(len(alive))]
        for m in range(3):
            h = (heading[me] + TURN[m]) % 4
            if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n]:
                continue
            b, hd, hg, al = board.copy(), heads.copy(), heading.astype(np.int8).copy(), alive.copy()
            moves = np.array([m if i == me else safe[i] for i in range(len(alive))], np.int64)
            nb_step(b, hd, hg, al, np.full(len(al), -1, np.int32), turn, moves)
            if not al[me]:                       # a head-on crash with a safe-moving opponent: the search's call
                continue
            feats[m] = value_features(b, hd, al, me, BASIC, 0)
            valid[m] = True
        rows.append((g["seed"], turn, me, feats, values, valid))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = np.load(a.data)
    from dataset import read_games
    order = list(dict.fromkeys(d["seed"].tolist()))[: a.n]
    chosen = set(order)
    wanted = {}
    for s_, t, r in zip(d["seed"], d["turn"], d["rider"]):
        if int(s_) in chosen:
            wanted.setdefault(int(s_), set()).add((int(t), int(r)))
    jobs = [(g, wanted[g["seed"]], a.every) for g in read_games(a.games) if g["seed"] in chosen]
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.depth, a.teacher)) as pool:
        for k, rows in enumerate(pool.map(label_game, jobs)):
            out += rows
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} games, {len(out)} positions, {time.time() - t0:.0f} s", flush=True)
    seed = np.array([r[0] for r in out], np.int64)
    np.savez_compressed(a.out, seed=seed, turn=np.array([r[1] for r in out], np.int32),
                        rider=np.array([r[2] for r in out], np.int8),
                        features=np.array([r[3] for r in out], np.float32),
                        values=np.array([r[4] for r in out], np.float64),
                        valid=np.array([r[5] for r in out], bool), test=seed % 10 == 0,
                        scale=np.array("place" if a.teacher else "cells"))
    summary = {"data": a.data, "depth": a.depth, "teacher": a.teacher or "territory", "games": len(jobs),
               "positions": len(out), "seconds": round(time.time() - t0)}
    print(json.dumps(summary))
    with open(HERE / "results" / "pairs.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
