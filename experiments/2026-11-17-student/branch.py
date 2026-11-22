"""Branch games (18 Nov): leaves the search would reach, played out for real. A stored 128x128 game is replayed to
turn t (the root); rider i then plays k turns as a search imagines them (uniform over its free moves, bad ones too;
every other rider by main's opponent table; k from the search's node depths, leaves.py), which gives the leaf;
from the leaf every rider is a real agent (rider i one of ours, ME; the others the FIELD), at 1 s a move (one tree, as the paired
games), to the end. Sealed riders are moved by the shared fill solver, as tron.evaluate --stop-sealed. The leaf
and every later position get the game's real outcome: no model judges them.

    python branch.py OUT_DIR --first 0 --count 10 [--split train]

One file per branch: OUT_DIR/<root game>_<t>_<i>_<k>.json with the replayed prefix, the simulated turns, the
continuation's moves (tron.record strings), the seats and the final ranks.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]

from leaves import DEPTH_P, DEPTHS, free_moves, roots, table, wall_bucket  # noqa: E402
from tron import archive  # noqa: E402
from tron.encoding import from_game, move_name  # noqa: E402
from tron.engine import DIRECTIONS, MOVES, OCCUPIED, Rider, TronGame, ask_agent  # noqa: E402
from tron.evaluate import load  # noqa: E402
from tron.optimized.fill import nb_fill_move, nb_isolated  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
MCTS, HOSTILE, STUDENT = "agents.mcts.play:play", "agents.mcts.play:play_c", "experiments.2026-11-17-student.agent:play"
TABLE, MM, VORONOI = "experiments.2026-11-17-student.table_rider:play", "agents.mm_brs_table.play:play", "agents.voronoi_greedy.play:play"
ME = [(MCTS, 0.5), (STUDENT, 0.35), (HOSTILE, 0.15)]          # the leaf's rider: one of ours (its own future is valued)
FIELD = [(TABLE, 0.5), (MM, 0.15), (MCTS, 0.15), (HOSTILE, 0.10), (VORONOI, 0.05), (STUDENT, 0.05)]
# the others: half the field plays like the real teams (table_rider), the rest strong searchers; play_c is main's MCTS
# with MCTS_HOSTILE_C=1:0.5 (Duarte's kept-space arena, variant C; branch.sh sets it)


def restart(gid, t):
    """A TronGame at turn t of an archived game (its own starts, its moves replayed)."""
    g = archive.load(gid)
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"])
    R = len(starts)
    game = TronGame(n_riders=R, size=int(g["size"]), max_turns=2000, seed=0)
    game.board[:] = 0
    game.owner[:] = -1
    game.riders = []
    for i, (r, c, h) in enumerate(starts):
        game.riders.append(Rider(i, f"Player {i + 1}", int(r), int(c), DIRECTIONS[int(h)]))
        game.board[r, c] = OCCUPIED
        game.owner[r, c] = i
    for turn in range(t):
        game.step({r.index: MOVES[int(moves[turn, r.index])] for r in game.alive})
    return game, moves[:t]


def simulate(game, me, k, tab, prev, rng):
    """k turns as a search imagines them; the moves played, or None when `me` died."""
    played = []
    pv = prev.copy()
    for _ in range(k):
        b, heads, heading, alive, _ = from_game(game)
        mv = {}
        for r in game.alive:
            j = r.index
            fm = free_moves(b, int(heads[j, 0]), int(heads[j, 1]), int(heading[j]))
            if not fm:
                m = 0
            elif j == me:
                m = fm[rng.integers(len(fm))]
            elif len(fm) > 1 and fm[0] == 0:
                p = tab[pv[j], len(fm) - 2, wall_bucket(b, int(heads[j, 0]), int(heads[j, 1]), int(heading[j]))]
                m = 0 if rng.random() < p else fm[1 + rng.integers(len(fm) - 1)]
            else:
                m = fm[rng.integers(len(fm))]
            mv[j] = MOVES[m]
            pv[j] = 0 if m == 0 else 1
        played.append({int(j): m for j, m in mv.items()})
        game.step(mv)
        if not game.riders[me].alive:
            return None
        if game.over:
            break
    return played


SEARCHERS = (MCTS, HOSTILE, STUDENT)              # seats whose search leaves root statistics in agents.mcts.play


def root_stats(forest):
    """Per move (straight, left, right): visits and mean value at the root, summed over the forest's trees; a move
    never tried has 0 visits and value nan."""
    child, visits, value = forest[0], forest[1], forest[2]
    out = []
    for a in range(3):
        n, tot = 0, 0.0
        for t in range(child.shape[0]):
            c = child[t, 0, a]
            if c >= 0:
                n += int(visits[t, c]); tot += float(value[t, c])
        out.append((n, tot / n if n else float("nan")))
    return [x[0] for x in out] + [x[1] for x in out]


def play_out(game, seats):
    """The rest of the game by the seated agents (1 s a move), sealed riders by the fill solver. With every searcher's
    move, its root statistics (root_stats) are kept: the sibling targets of the student's own search."""
    from agents.mcts import play as P
    plays = [load(a) for a in seats]
    sealed, record, times, roots = {}, [], {}, []
    while not game.over:
        board, heads, heading, alive, _ = from_game(game)
        for r in game.alive:
            if r.index not in sealed and nb_isolated(board, heads, alive, r.index):
                sealed[r.index] = game.turn
        mv, st = {}, {}
        for r in game.alive:
            if r.index in sealed:
                mv[r.index] = move_name(int(nb_fill_move(board, heads, heading, r.index)))
            else:
                P._reuse["tree"] = None
                mv[r.index], el = ask_agent(plays[r.index], game, r.index, 1.0)
                times.setdefault(r.index, []).append(el)
                if seats[r.index] in SEARCHERS and P._reuse["tree"] is not None:
                    st[int(r.index)] = root_stats(P._reuse["tree"])
        record.append({int(j): m for j, m in mv.items()})
        roots.append(st)
        game.step(mv)
    ranks = {r.index: rank for r, rank in game.ranking()}
    return record, ranks, times, sealed, roots


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tab = table()
    index = {r["id"]: r for r in archive.index()}
    for n in range(a.first, a.first + a.count):
        rng = np.random.default_rng(1_000_000 + n)                     # branch n is the same wherever it runs
        name, t, i = roots(a.split, 1, rng)[0]
        gid = str(np.load(Path(H, "rootcnn/games", name))["game"])
        k = int(rng.choice(DEPTHS, p=DEPTH_P))
        path = out / f"{n:06d}.json"
        if path.exists():
            continue
        t0 = time.time()
        game, prefix = restart(gid, t)
        prev = np.zeros(len(game.riders), np.int64)
        sim = simulate(game, i, k, tab, prev, rng)
        if sim is None or game.over:
            path.write_text(json.dumps({"root": gid, "t": t, "rider": i, "k": k, "dropped": "rider died or game over"}))
            continue
        pick = lambda pool: pool[rng.choice(len(pool), p=np.array([w for _, w in pool]) / sum(w for _, w in pool))][0]  # noqa: E731
        seats = [pick(ME) if j == i else pick(FIELD) for j in range(len(game.riders))]
        alive_at_leaf = [r.index for r in game.alive]
        record, ranks, times, sealed, stats = play_out(game, seats)
        path.write_text(json.dumps({"root": gid, "t": t, "rider": i, "k": k, "sim": sim, "seats": seats,
                                    "alive_at_leaf": alive_at_leaf, "continuation": record,
                                    "root_stats": stats,
                                    "ranks": {str(j): float(v) for j, v in ranks.items()},
                                    "sealed": {str(j): v for j, v in sealed.items()},
                                    "slow_moves": int(sum(x > 1.0 for v in times.values() for x in v)),
                                    "seconds": round(time.time() - t0)}))
        print(f"branch {n}: root t={t} rider {i} k={k}, {len(record)} turns played out, {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
