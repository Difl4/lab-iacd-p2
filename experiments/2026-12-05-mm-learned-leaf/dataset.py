"""Positions of generate.py's games for the minimax leaf: every EVERY turns, each living rider not yet sealed off (and
for 50 turns after it is), its BASIC numbers and its final place among the riders alive then.

    python dataset.py GAMES.jsonl [GAMES2.jsonl ...] --out results/data_d1.npz [--every 10]

The numbers are agents.mcts.value.value_features, the very function mm_brs_value's leaf calls, so a net trained here
sees at a leaf what it saw in training. The target is experiments/2026-11-10-leaf-value's: 1 = outlives all the
riders alive now, 0 = the first of them to go, ties halfway. One game in ten (seed % 10 == 0) is held out.
A rider stops being sampled 50 turns after it is sealed off: past that its place is settled by region sizes, and
long fills (riders alive to turn 2000) would swamp the open game the search plays.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from agents.mcts.value import BASIC, value_features  # noqa: E402
from tron.encoding import from_game  # noqa: E402
from tron.engine import TronGame  # noqa: E402
from tron.record import DEAD, MOVES  # noqa: E402

AFTER_SEALED = 50


def target(ranks, alive, me):
    """Rider `me`'s final place among the riders alive now, scaled to [0, 1] (1 = best)."""
    better = sum(1.0 if ranks[i] < ranks[me] else 0.5 if ranks[i] == ranks[me] else 0.0
                 for i in range(len(alive)) if alive[i] and i != me)
    a = int(alive.sum())
    return (a - 1 - better) / max(1, a - 1)


def positions(g, every):
    """(turn, rider, board, heads, heading, alive) of game record `g` at the sampled turns, riders as above."""
    riders = len(g["ranks"])
    game = TronGame(n_riders=riders, size=128, max_turns=2000, seed=g["seed"])
    sealed = [s if s is not None else 10 ** 9 for s in g["sealed"]]
    for turn, codes in enumerate(g["moves"]):
        if game.over:
            break
        if turn % every == 0:
            board, heads, heading, alive, _ = from_game(game)
            if alive.sum() > 1:
                for me in np.flatnonzero(alive):
                    if turn <= sealed[me] + AFTER_SEALED:
                        yield turn, int(me), board, heads, heading, alive
        game.step({i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD})


def game_rows(g, every):
    ranks = np.asarray(g["ranks"], float)
    out = []
    for turn, me, board, heads, heading, alive in positions(g, every):
        f = value_features(board, heads.astype(np.int32), alive, me, BASIC, 0)
        out.append((f.astype(np.float32), target(ranks, alive, me), turn, me))
    return out


def read_games(paths):
    """generate.py's game lines, from plain or gzipped (.gz) files."""
    for p in paths:
        with (gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)) as f:
            for line in f:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    F, Y, T, R, S = [], [], [], [], []
    for k, g in enumerate(read_games(a.games)):
        if a.limit and k >= a.limit:
            break
        for f, y, turn, me in game_rows(g, a.every):
            F.append(f)
            Y.append(y)
            T.append(turn)
            R.append(me)
            S.append(g["seed"])
        if k % 200 == 0:
            print(f"{k + 1} games, {len(Y)} samples", flush=True)
    S = np.array(S, np.int64)
    np.savez_compressed(a.out, features=np.array(F, np.float32), target=np.array(Y, np.float32),
                        turn=np.array(T, np.int32), rider=np.array(R, np.int8), seed=S, test=S % 10 == 0)
    print(f"{len(set(S.tolist()))} games, {len(Y)} samples ({int((S % 10 == 0).sum())} test) -> {a.out}")


if __name__ == "__main__":
    main()
