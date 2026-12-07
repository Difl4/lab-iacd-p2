"""Each of our moves played to the end (AggreVaTe, Ross & Bagnell 2014; Tesauro & Galperin 1996): the place we finish
after it, the cost-to-go that no territory teacher sees.

    python rollouts.py results/pairs_dg2.npz results/games_dg2.jsonl.gz --n 2000 --out results/rollouts_dg2.npz \
        --net results/nets/dg2.npz

Positions: --n positions drawn (seed 0) from a pairs.py file whose game is in GAMES, among those where the move is a
real choice for territory: two or more moves that its search (the file's depth) does not see kill us, the best two
within --gap cells. For each of our three moves (not into a wall): the game is copied at that turn, every other
rider plays the move it played in the game (moves are simultaneous, so it did not see ours), we play the move, and
from there all 8 riders are mm_brs_fast at depth 1 to the end (sealed riders fill, as generate.py). The value is our
final place among the riders alive at the position (dataset.py's target, 1 = outlives them all). Deterministic: one
continuation per move.

Then the comparison: on the positions where the three outcomes are not all equal, how often territory's search (1 and
2 rounds deep) and --net's 1-round search pick a move whose continuation ends best, and how many places their pick
loses against the best and against a random safe move. Appended to results/rollouts.jsonl.
"""

import argparse
import copy
import json
import os
import subprocess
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

PY = sys.executable


def finish(game, play):
    """Play `game` to the end as generate.py does: sealed riders fill, the others ask `play` (no time limit)."""
    from tron.encoding import from_game, move_name
    from tron.engine import ask_agent
    from tron.optimized.fill import nb_fill_move, nb_isolated
    sealed = set()
    while not game.over:
        board, heads, heading, alive, _ = from_game(game)
        moves = {}
        for rider in game.alive:
            i = rider.index
            if i not in sealed and nb_isolated(board, heads, alive, i):
                sealed.add(i)
            if i in sealed:
                moves[i] = move_name(int(nb_fill_move(board, heads, heading, i)))
            else:
                moves[i] = ask_agent(play, game, i, 1e9)[0]
        game.step(moves)
    return np.array([r for _, r in sorted((rd.index, rank) for rd, rank in game.ranking())])


def branch_game(args):
    g, wanted = args
    from agents.mm_paranoid_all import search as minimax
    from dataset import target
    from tron.encoding import DC, DR, TURN, from_game, move_name
    from tron.engine import TronGame
    from tron.evaluate import load
    from tron.record import DEAD, MOVES
    minimax.TIME_LIMIT, minimax.MAX_DEPTH = 1e9, 1
    play = load("agents.mm_brs_fast.play:play")
    game = TronGame(n_riders=len(g["ranks"]), size=128, max_turns=2000, seed=g["seed"])
    rows = []
    for turn, codes in enumerate(g["moves"]):
        if game.over or not wanted:
            break
        played = {i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD}
        for me in sorted(wanted.pop(turn, ())):
            board, heads, heading, alive, _ = from_game(game)
            n = board.shape[0]
            values, valid = np.full(3, np.nan), np.zeros(3, bool)
            t0 = time.time()
            for m in range(3):
                h = (heading[me] + TURN[m]) % 4
                if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n]:
                    continue
                branch = copy.deepcopy(game)
                branch.step({**played, me: move_name(m)})
                values[m] = target(finish(branch, play), alive, me)
                valid[m] = True
            rows.append((g["seed"], turn, me, values, valid, time.time() - t0, int(alive.sum())))
        game.step(played)
    return rows


def label(sample, games, depth, teacher, out, workers):
    if not (HERE / out).exists():
        cmd = [PY, "pairs.py", sample, *games, "--depth", str(depth), "--n", "100000", "--workers", str(workers),
               "--out", out]
        if teacher:
            cmd += ["--teacher", teacher]
        subprocess.run(cmd, cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    return np.load(HERE / out)


def compare(r, lab):
    """Per chooser: share of positions where it picks a move whose continuation ends best, mean places lost to the
    best, and the same for a uniformly random valid move."""
    v, ok, alive = r["values"], r["valid"], r["alive"]
    keep = (ok.sum(1) >= 2) & (np.nanmax(v, 1) > np.nanmin(v, 1))
    scale = alive - 1                                  # target units -> places
    best = np.nanmax(v, 1)
    out = {"positions": int(len(v)), "outcomes_differ": int(keep.sum())}
    rand = np.nanmean(np.where(ok, best[:, None] - v, np.nan), 1)
    rand_top = np.nanmean(np.where(ok, (v == best[:, None]).astype(float), np.nan), 1)
    out["random"] = {"picks_best": round(float(rand_top[keep].mean()), 4),
                     "places_lost": round(float((rand * scale)[keep].mean()), 4)}
    for name, f in lab.items():
        s = np.where(ok, f["values"], -np.inf)
        pick = s.argmax(1)
        got = v[np.arange(len(v)), pick]
        out[name] = {"picks_best": round(float((got == best)[keep].mean()), 4),
                     "places_lost": round(float(((best - got) * scale)[keep].mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pairs")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--gap", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = HERE / a.out
    if not out.exists():
        p = np.load(a.pairs)
        v = np.where(p["valid"], p["values"], -np.inf)
        live = p["valid"] & (v > -WIN / 2)
        top2 = np.sort(v, 1)[:, -2:]
        from dataset import read_games
        games = {g["seed"]: g for g in read_games(a.games)}
        choice = (live.sum(1) >= 2) & (top2[:, 1] - top2[:, 0] < a.gap) & np.isin(p["seed"], list(games))
        rows = np.random.default_rng(0).choice(np.flatnonzero(choice), min(a.n, choice.sum()), replace=False)
        wanted = {}
        for i in rows:
            wanted.setdefault(int(p["seed"][i]), {}).setdefault(int(p["turn"][i]), set()).add(int(p["rider"][i]))
        print(f"{choice.sum()} positions with a close choice, {len(rows)} drawn from {len(wanted)} games", flush=True)
        jobs = sorted(((games[s], w) for s, w in wanted.items()), key=lambda j: -sum(map(len, j[1].values())))
        res = []
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as pool:
            for k, rs in enumerate(pool.map(branch_game, jobs)):
                res += rs
                if k % 25 == 0:
                    print(f"{k + 1}/{len(jobs)} games, {len(res)} positions, {time.time() - t0:.0f} s", flush=True)
        res.sort(key=lambda x: (x[0], x[1], x[2]))
        seed = np.array([x[0] for x in res], np.int64)
        np.savez_compressed(out, seed=seed, turn=np.array([x[1] for x in res], np.int32),
                            rider=np.array([x[2] for x in res], np.int8),
                            values=np.array([x[3] for x in res]), valid=np.array([x[4] for x in res]),
                            alive=np.array([x[6] for x in res], np.int32), seconds=np.array([x[5] for x in res]),
                            test=seed % 10 == 0)
        print(f"{len(res)} positions in {time.time() - t0:.0f} s -> {a.out}", flush=True)
    r = np.load(out)
    sample = a.out.replace(".npz", "_sample.npz")
    np.savez_compressed(HERE / sample, seed=r["seed"], turn=r["turn"], rider=r["rider"])
    stem = a.out.replace(".npz", "")
    lab = {"territory_2": label(sample, a.games, 2, "", f"{stem}_d2.npz", a.workers),
           "territory_1": label(sample, a.games, 1, "", f"{stem}_d1.npz", a.workers),
           "net_1": label(sample, a.games, 1, a.net, f"{stem}_net1.npz", a.workers)}
    key = lambda f: list(zip(f["seed"].tolist(), f["turn"].tolist(), f["rider"].tolist()))   # noqa: E731
    want = key(r)
    for name, f in lab.items():                    # pairs.py keeps the games file's order: put it in ours
        at = {k: i for i, k in enumerate(key(f))}
        assert set(at) == set(want), name
        order = np.array([at[k] for k in want])
        lab[name] = {"values": f["values"][order]}
    summary = {"rollouts": a.out, "net": a.net, **compare(r, lab)}
    print(json.dumps(summary))
    with open(HERE / "results" / "rollouts.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
