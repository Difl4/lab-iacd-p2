"""Bottlenecks: when territory's move leaves our space hanging on one cell, does a move without that end better?

    python gargalo.py results/pairs_dg2.npz results/games_dg2.jsonl.gz --n 500 --k 4 --out results/gargalo_dg2.npz
    python gargalo.py results/pairs_dg1.npz results/games_dg1.jsonl.gz --n 500 --k 4 --out results/gargalo_dg1.npz

Territory counts every cell we reach first as ours, also when our region is two parts joined by one cell (an
articulation point): we can fill only one of them, or an opponent plugs the cell. agents.mcts.value.plug_facts finds
the plug that cuts off the most. For the positions of a pairs.py file (its depth-2 territory values), the child of
each of our moves (our move, the opponents' first safe move, as pairs.py) gets its plug facts. A move is in danger
when its plug is near (<= --reach of our steps), an opponent can get there about as soon as we can (margin <= --margin)
and it cuts off a lot (>= --big of the region and >= --min-cells cells): on an open board the plug that cuts the most
is usually far away and nobody's business, so only near ones count. Kept: positions where territory's best move is
in danger and another move that territory's search does not see kill us is not (the best such by territory). Of those,
--n (seed 0): both moves played to the end as rollouts.py, --k times each with the same --k games (the first as
played, then each time the next farthest rider plays another safe move on that turn: the chaos of noise.py averaged
out). Our mean place after each move, and how much the move without the bottleneck gains, with a 95% interval
over positions, also by the plug's margin (the nearest opponent's steps to it minus ours: <= 0 or 1-2). Appended to
results/gargalo.jsonl.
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
from fit import WIN  # noqa: E402


def scan_game(args):
    """Per wanted position: the plug facts (region, kept, lost, our steps, margin) of each move's child."""
    g, wanted = args
    from dataset import positions
    from agents.mcts.value import plug_facts
    from agents.mm_paranoid.search import first_safe_move
    from tron.encoding import DC, DR, TURN
    from tron.optimized.rules import nb_step
    rows = []
    for turn, me, board, heads, heading, alive in positions(g, 10):
        if (turn, me) not in wanted:
            continue
        heads = heads.astype(np.int32)
        n = board.shape[0]
        facts = np.zeros((3, 5))
        safe = [first_safe_move(board, heads, heading, i) for i in range(len(alive))]
        for m in range(3):
            h = (heading[me] + TURN[m]) % 4
            if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n]:
                continue
            b, hd, hg, al = board.copy(), heads.copy(), heading.astype(np.int8).copy(), alive.copy()
            moves = np.array([m if i == me else safe[i] for i in range(len(alive))], np.int64)
            nb_step(b, hd, hg, al, np.full(len(al), -1, np.int32), turn, moves)
            if al[me]:
                facts[m] = plug_facts(b, hd, al, me)
        rows.append((g["seed"], turn, me, facts))
    return rows


def play_game(args):
    """Per chosen position: our place after each of the two moves, in --k games each."""
    g, wanted, k = args
    from agents.mm_paranoid_all import search as minimax
    from dataset import target
    from rollouts import finish
    from tron.encoding import DC, DR, TURN, from_game, move_name
    from tron.engine import TronGame
    from tron.evaluate import load
    from tron.record import DEAD, MOVES
    minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, 1
    play = load("agents.mm_brs_fast.play:play")
    names = {"forward": 0, "left": 1, "right": 2}
    game = TronGame(n_riders=len(g["ranks"]), size=128, max_turns=2000, seed=g["seed"])
    rows = []
    for turn, codes in enumerate(g["moves"]):
        if game.over or not wanted:
            break
        played = {i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD}
        for me, pick, alt in wanted.pop(turn, ()):
            board, heads, heading, alive, _ = from_game(game)
            n = board.shape[0]
            far = []                                   # riders with another safe move, farthest first
            for i in np.flatnonzero(alive):
                if i == me:
                    continue
                other = [m for m in range(3) if m != names.get(played[i], -1)
                         and board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                   (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]
                if other:
                    dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
                    dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
                    far.append((min(dr, n - dr) + min(dc, n - dc), int(i), other[0]))
            far.sort(reverse=True)
            variants = [None] + far[: k - 1]
            places = np.full((2, k), np.nan)
            for j, ours in enumerate((pick, alt)):
                for v, var in enumerate(variants):
                    moves = {**played, me: move_name(ours)}
                    if var is not None:
                        moves[var[1]] = move_name(var[2])
                    branch = copy.deepcopy(game)
                    branch.step(moves)
                    places[j, v] = target(finish(branch, play), alive, me)
            rows.append((g["seed"], turn, me, places, int(alive.sum())))
        game.step(played)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pairs")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--big", type=float, default=0.2)
    ap.add_argument("--min-cells", type=int, default=40)
    ap.add_argument("--reach", type=int, default=15)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from dataset import read_games
    games = {g["seed"]: g for g in read_games(a.games)}
    p = np.load(a.pairs)
    t0 = time.time()
    scan = HERE / a.out.replace(".npz", "_scan.npz")
    if not scan.exists():
        wanted = {}
        for s, t, r in zip(p["seed"], p["turn"], p["rider"]):
            if int(s) in games:
                wanted.setdefault(int(s), set()).add((int(t), int(r)))
        res = []
        with ProcessPoolExecutor(a.workers) as pool:
            for rs in pool.map(scan_game, [(games[s], w) for s, w in wanted.items()]):
                res += rs
        np.savez_compressed(scan, seed=np.array([x[0] for x in res]), turn=np.array([x[1] for x in res]),
                            rider=np.array([x[2] for x in res]), facts=np.array([x[3] for x in res]))
        print(f"scanned {len(res)} positions in {time.time() - t0:.0f} s", flush=True)
    sc = np.load(scan)
    at = {k: i for i, k in enumerate(zip(sc["seed"].tolist(), sc["turn"].tolist(), sc["rider"].tolist()))}
    order = np.array([at[k] for k in zip(p["seed"].tolist(), p["turn"].tolist(), p["rider"].tolist())])
    facts = sc["facts"][order]
    region, lost, margin = facts[..., 0], facts[..., 2], facts[..., 4]
    v = np.where(p["valid"], p["values"], -np.inf)
    live = p["valid"] & (v > -WIN / 2)
    pick = v.argmax(1)
    rows = np.arange(len(v))
    frac = np.where(region > 0, lost / np.maximum(region, 1), 0)
    danger = (lost >= a.min_cells) & (frac >= a.big) & (facts[..., 3] <= a.reach) & (margin <= a.margin)
    big = danger[rows, pick] & live[rows, pick]
    small = live & ~danger
    small[rows, pick] = False
    alt = np.where(small, v, -np.inf).argmax(1)
    chosen = np.flatnonzero(big & small.any(1))
    print(f"{len(v)} positions; territory's move is in danger in {int(big.sum())}, with a move that is not in "
          f"{len(chosen)}", flush=True)
    draw = np.random.default_rng(0).choice(chosen, min(a.n, len(chosen)), replace=False)
    out = HERE / a.out
    if not out.exists():
        wanted = {}
        for i in draw:
            wanted.setdefault(int(p["seed"][i]), {}).setdefault(int(p["turn"][i]), []).append(
                (int(p["rider"][i]), int(pick[i]), int(alt[i])))
        jobs = sorted(((games[s], w, a.k) for s, w in wanted.items()), key=lambda j: -sum(map(len, j[1].values())))
        res = []
        with ProcessPoolExecutor(a.workers) as pool:
            for j, rs in enumerate(pool.map(play_game, jobs)):
                res += rs
                if j % 25 == 0:
                    print(f"{j + 1}/{len(jobs)} games, {len(res)} positions, {time.time() - t0:.0f} s", flush=True)
        res.sort(key=lambda x: (x[0], x[1], x[2]))
        np.savez_compressed(out, seed=np.array([x[0] for x in res]), turn=np.array([x[1] for x in res]),
                            rider=np.array([x[2] for x in res]), places=np.array([x[3] for x in res]),
                            alive=np.array([x[4] for x in res]))
    r = np.load(out)
    idx = np.array([{k: i for i, k in enumerate(zip(p["seed"].tolist(), p["turn"].tolist(),
                                                     p["rider"].tolist()))}[k]
                    for k in zip(r["seed"].tolist(), r["turn"].tolist(), r["rider"].tolist())])
    mean = np.nanmean(r["places"], 2)                         # (N, 2): territory's move, the move without a split
    gain = (mean[:, 1] - mean[:, 0]) * (r["alive"] - 1)       # places gained by the move without the split
    rng = np.random.default_rng(0)

    def ci(x):
        if len(x) == 0:
            return None
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3),
                round(float(np.percentile(bs, 97.5)), 3)]

    m = margin[idx, pick[idx]]
    gap = v[idx, pick[idx]] - v[idx, alt[idx]]
    summary = {"pairs": a.pairs, "k": a.k, "big": a.big, "min_cells": a.min_cells, "reach": a.reach, "margin": a.margin,
               "positions_scanned": int(len(v)), "big_split": int(big.sum()), "eligible": int(len(chosen)),
               "played": int(len(r["seed"])), "seconds": round(time.time() - t0),
               "gain_places": ci(gain), "alt_better": round(float((gain > 0).mean()), 4),
               "alt_worse": round(float((gain < 0).mean()), 4),
               "gain_margin_le_0": ci(gain[m <= 0]), "gain_margin_1_2": ci(gain[m > 0]),
               "territory_gap_cells_median": float(np.median(gap)),
               "gain_gap_le_30": ci(gain[gap <= 30]), "gain_gap_gt_30": ci(gain[gap > 30])}
    print(json.dumps(summary))
    with open(HERE / "results" / "gargalo.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
