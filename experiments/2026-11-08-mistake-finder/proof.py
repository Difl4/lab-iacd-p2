"""Proof layer, level 1: where a deep minimax would have avoided a trap, checked by replaying both moves.

    python proof.py OUT.jsonl RUN_FILES... --net NET.npz --workers 18 [--limit 10] [--back 6] [--horizon 40]

Trap event: a rider sealed (alone in its region) into < SMALL cells. For the BACK turns before its seal, the
paranoid minimax (agents/mm_paranoid/search.py, team of the 2 nearest opponents) searches its move with LIMIT
seconds instead of 0.75; we keep its move, value (|value| >= WIN: a proof) and depth. Where it differs from the move
played, both moves are replayed HORIZON turns, SEEDS times each: the rider and its 2 nearest opponents move by MCTS
(net, 400 iterations, one tree), the others repeat their recorded moves. Outcome: the rider's usable cells at the
end (0 if dead; its region if still open).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SMALL = 50
SEEDS = 2
DIRS = ("north", "east", "south", "west")
NAMES = ("forward", "left", "right")


def states(rec):
    """(board, heads, heading, alive) before every turn, and each rider's (seal turn, region cells)."""
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.fill import nb_isolated, nb_region
    from tron.optimized.rules import nb_step
    R = len(rec["players"])
    board, heads, heading, alive, death = from_game(TronGame(n_riders=R, size=rec["size"], seed=rec["seed"]))
    snaps, sealed, turn = [], {}, 0
    for codes in rec["moves"]:
        snaps.append((board.copy(), heads.copy(), heading.copy(), alive.copy()))
        for i in np.flatnonzero(alive):
            if int(i) not in sealed and nb_isolated(board, heads, alive, int(i)):
                sealed[int(i)] = (turn, int(nb_region(board, int(heads[i, 0]), int(heads[i, 1])).sum()))
        moves = np.array(["FLR".index(c) if c in "FLR" else 0 for c in codes], np.int32)
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    return snaps, sealed


def minimax(board, heads, heading, alive, me, limit):
    import agents.mm_paranoid.search as S
    n = board.shape[0]
    team = S.nearest_opponents(heads, alive, me, n, S.OPPONENTS)
    if not team:
        return None
    riders = [me, *team]
    state = (board.copy(), heads[riders].copy(), heading[riders].copy(), np.ones(len(riders), np.bool_))
    S.deadline = time.perf_counter() + limit
    best = None
    for depth in range(1, S.MAX_DEPTH + 1):
        try:
            move, value = S.search(state, depth)
        except S.OutOfTime:
            break
        best = (int(move), float(value), depth)
        if abs(value) >= S.WIN:
            break
    return best, team


def outcome(rec, snap, t, me, first, involved, horizon, seed):
    """The rider's usable cells after `horizon` turns from turn t, playing `first` now."""
    from agents.mcts import play as P
    from tron.optimized.fill import nb_isolated, nb_region, nb_usable
    from tron.optimized.rules import nb_step
    board, heads, heading, alive = (a.copy() for a in snap)
    death = np.full(len(alive), -1, np.int32)
    turn = t
    for k in range(horizon):
        if not alive[me] or alive.sum() < 2 or t + k >= len(rec["moves"]):
            break
        codes = rec["moves"][t + k]
        moves = np.array(["FLR".index(c) if c in "FLR" else 0 for c in codes], np.int32)
        for i in involved:
            if not alive[i]:
                continue
            if i == me and k == 0:
                moves[i] = first
                continue
            others = [j for j in np.flatnonzero(alive) if j != i]
            P._seed = lambda h, b, s=seed, k=k, i=i: 7_919 * (s + 1) + 31 * k + i
            P._reuse["tree"] = None
            moves[i] = NAMES.index(P.play(board.copy(), (int(heads[i, 0]), int(heads[i, 1]), DIRS[heading[i]]),
                                          [(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others]))
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    if not alive[me]:
        return 0
    r, c = int(heads[me, 0]), int(heads[me, 1])
    return int(nb_usable(board, r, c)) if nb_isolated(board, heads, alive, me) else int(nb_region(board, r, c).sum())


def one(args):
    rec, net, limit, back, horizon = args
    os.environ.update(MCTS_THREADS="1", MCTS_ITERATIONS="400", MCTS_NET=net, MCTS_OPPONENTS="7", MCTS_PUCT="1.0")
    snaps, sealed = states(rec)
    rows = []
    for me, (s, cells) in sealed.items():
        if cells >= SMALL:
            continue
        for t in range(max(1, s - back), s):
            board, heads, heading, alive = snaps[t]
            if not alive[me]:
                continue
            from tron.optimized.fill import nb_isolated
            if nb_isolated(board, heads, alive, me):
                continue
            found = minimax(board, heads, heading, alive, me, limit)
            if found is None or found[0] is None:
                continue
            (move, value, depth), team = found
            played = "FLR".index(rec["moves"][t][me]) if rec["moves"][t][me] in "FLR" else 0
            row = dict(seed=rec["seed"], agent=rec["players"][me], rider=me, t=t, seal=s, region=cells, played=played,
                       minimax=move, value=value, depth=depth, proof=abs(value) >= 1e6)
            if move != played:
                involved = [me, *[int(j) for j in team]]
                row["played_cells"] = [outcome(rec, snaps[t], t, me, played, involved, horizon, k) for k in range(SEEDS)]
                row["minimax_cells"] = [outcome(rec, snaps[t], t, me, move, involved, horizon, k) for k in range(SEEDS)]
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--net", required=True)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--back", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--games", type=int, default=0)
    a = ap.parse_args()
    recs = []
    for f in a.files:
        d = json.loads(Path(f).read_text())
        for seed, mv in zip(d["seeds"], d["moves"]):
            if mv:
                recs.append({"players": d["lineup"], "size": d["size"], "max_turns": d["max_turns"], "seed": seed, "moves": mv})
    recs = recs[:a.games] if a.games else recs
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for k, rows in enumerate(ex.map(one, [(r, a.net, a.limit, a.back, a.horizon) for r in recs])):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{k + 1}/{len(recs)} game: {len(rows)} positions", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
