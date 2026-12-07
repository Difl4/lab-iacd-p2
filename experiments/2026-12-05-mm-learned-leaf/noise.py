"""Chaos or noise? rollouts.py found that our three moves often end in different places, yet nothing predicts which.
Either the moves really differ and one continuation is too noisy to show it, or the game is chaotic: any small change
anywhere sends it elsewhere. Here the same move is played again with one change far from us.

    python noise.py results/rollouts_dg2.npz results/games_dg2.jsonl.gz --n 600

For --n positions of the rollouts file (seed 0) with two or more moves: our move is the first valid one, and the
rider farthest from us (torus Manhattan distance) plays, on that turn only, another safe move than the one it played;
everything else as rollouts.py (mm_brs_fast at depth 1 to the end). Compared with the rollouts file's continuation of
the same move: how often our place changes and by how much, against the same numbers between two of our different
moves. Also --check positions replayed with no change at all, which must give the rollouts file's values exactly.
Appended to results/noise.jsonl.
"""

import argparse
import copy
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


def perturbed_game(args):
    g, wanted = args                     # wanted: {turn: [(me, our move, change: bool)]}
    from agents.mm_paranoid_all import search as minimax
    from dataset import target
    from rollouts import finish
    from tron.encoding import DC, DR, TURN, from_game, move_name
    from tron.engine import TronGame
    from tron.evaluate import load
    from tron.record import DEAD, MOVES
    minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, 1
    play = load("agents.mm_brs_fast.play:play")
    names = {name: k for k, name in enumerate(("forward", "left", "right"))}
    game = TronGame(n_riders=len(g["ranks"]), size=128, max_turns=2000, seed=g["seed"])
    rows = []
    for turn, codes in enumerate(g["moves"]):
        if game.over or not wanted:
            break
        played = {i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD}
        for me, m, change in wanted.pop(turn, ()):
            board, heads, heading, alive, _ = from_game(game)
            n = board.shape[0]
            moves = {**played, me: move_name(m)}
            far = -1
            if change:
                def safe(i, k):
                    h = (heading[i] + TURN[k]) % 4
                    return board[(heads[i, 0] + DR[h]) % n, (heads[i, 1] + DC[h]) % n] == 0
                dist = {}
                for i in np.flatnonzero(alive):
                    if i == me:
                        continue
                    others = [k for k in range(3) if k != names.get(played[i], -1) and safe(i, k)]
                    if others:
                        dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
                        dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
                        dist[int(i)] = (min(dr, n - dr) + min(dc, n - dc), others[0])
                if not dist:
                    continue
                far = max(dist, key=lambda i: dist[i][0])
                moves[far] = move_name(dist[far][1])
            branch = copy.deepcopy(game)
            branch.step(moves)
            rows.append((g["seed"], turn, me, m, change, far, dist[far][0] if change else 0,
                         target(finish(branch, play), alive, me)))
        game.step(played)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rollouts")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--check", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    r = np.load(a.rollouts)
    v, ok, alive = r["values"], r["valid"], r["alive"]
    cand = np.flatnonzero(ok.sum(1) >= 2)
    rng = np.random.default_rng(0)
    rows = rng.choice(cand, min(a.n, len(cand)), replace=False)
    checks = set(rows[: a.check].tolist())
    from dataset import read_games
    games = {g["seed"]: g for g in read_games(a.games)}
    wanted = {}
    for i in rows:
        m = int(np.flatnonzero(ok[i])[0])
        w = wanted.setdefault(int(r["seed"][i]), {}).setdefault(int(r["turn"][i]), [])
        w.append((int(r["rider"][i]), m, True))
        if int(i) in checks:
            w.append((int(r["rider"][i]), m, False))
    jobs = [(games[s], w) for s, w in wanted.items()]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, rs in enumerate(pool.map(perturbed_game, jobs)):
            res += rs
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} games, {len(res)} continuations, {time.time() - t0:.0f} s", flush=True)
    at = {(int(s), int(t), int(me)): i for i, (s, t, me) in enumerate(zip(r["seed"], r["turn"], r["rider"]))}
    same, diff_same, checked = [], [], []
    for s, t, me, m, change, far, dist, val in res:
        i = at[(s, t, me)]
        base = v[i, m]
        if not change:
            checked.append(val == base)
            continue
        scale = alive[i] - 1
        same.append(((val != base), abs(val - base) * scale, dist))
        others = [k for k in range(3) if k != m and ok[i, k]]
        diff_same.append(((v[i, others[0]] != base), abs(v[i, others[0]] - base) * scale))
    same, diff_same = np.array(same), np.array(diff_same)
    summary = {"rollouts": a.rollouts, "positions": int(len(same)), "seconds": round(time.time() - t0),
               "replays_identical": f"{sum(checked)}/{len(checked)}",
               "far_rider_distance_median": float(np.median(same[:, 2])),
               "same_move_far_change": {"place_changes": round(float(same[:, 0].mean()), 4),
                                        "mean_places": round(float(same[:, 1].mean()), 3)},
               "other_move": {"place_changes": round(float(diff_same[:, 0].mean()), 4),
                              "mean_places": round(float(diff_same[:, 1].mean()), 3)}}
    print(json.dumps(summary))
    with open(HERE / "results" / "noise.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
