"""Training shards from other games (21 Nov, Tiago: the full-second games and the staff's daily games, more variety of
opponents): positions of stored games labelled by the loop's own search (net1's priors, the loop's last opponent
table, ITERATIONS iterations, one tree: the labels of loop_table/run), written in generate.py's shard format plus the
game's start (start_heads, start_heading), so fovea.py and fovea_train.py read them as they read the loop's. Only the
positions change; the labeller is the loop's.

    PYTHONPATH=loop_table/code python varied_shards.py OUT_DIR GAME... [--per-game 300 --workers 3]

GAME: an archive .npz (tron/archive.py: moves, starts) or a tron.evaluate .json (each game in it; starts from its
seeds). A position is a living rider not yet sealed off (nb_endgame_move < 0) at some turn; PER_GAME of them per game,
drawn uniformly (seeded by the file name), all riders' windows read at the turn they are taken.
"""
import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np

from agents.mcts.optimized import nb_endgame_move, nb_leaf_value, nb_search_net, new_tree
from agents.mcts.standard import load_net, read_table
from agents.mcts.train.generate import CAPACITY, _tree_seed

FULL = 2                 # generate.py's kind of a full search
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.batch import CHANNELS, nb_batch_windows
from tron.optimized.rules import nb_ranks, nb_step

N = 128
CODES = {"F": 0, "L": 1, "R": 2}
NET = os.path.expanduser("~/lab-iacd-data/loop_table/code/agents/mcts/weights/net1.npz")
TABLE = os.path.expanduser("~/lab-iacd-data/loop_table/run/gen_004/straight.json")


def games_of(path):
    """(name, starts (R, 3) or None, seed or None, moves (T, R) int32) for each game in the file."""
    p = Path(path)
    if p.suffix == ".npz":
        d = np.load(p)
        return [(p.stem, d["starts"].astype(np.int32), None, d["moves"].astype(np.int32))]
    d = json.load(open(p))
    out = []
    for k, (seed, rows) in enumerate(zip(d["seeds"], d["moves"])):
        moves = np.array([[CODES.get(ch, 0) for ch in row] for row in rows], np.int32)
        out.append((f"{p.parent.parent.name}_{p.stem}_{k}", None, int(seed), moves))
    return out


def start(starts, seed, riders):
    if starts is None:
        return from_game(TronGame(n_riders=riders, size=N, seed=seed))
    board = np.zeros((N, N), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = starts[:, 2].astype(np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, heading, np.ones(riders, np.bool_), np.full(riders, -1, np.int32)


def one(name, starts, seed, moves, out, per_game, iterations, window=31, table_path=TABLE, key=None, positions=None):
    """table_path, key (the trees' seed), positions ((turn, rider) pairs instead of the draw): a loop game's own, to
    check its labels are reproduced (check_varied.py)."""
    dst = os.path.join(out, name + ".npz")
    if os.path.exists(dst):
        return 0
    riders = moves.shape[1]
    crop, weights = load_net(NET)
    table = read_table(table_path)
    board, heads, heading, alive, death = start(starts, seed, riders)
    s0h, s0g = heads.copy(), heading.copy()
    # pass 1: every open (rider, turn), to draw from
    b, h, g, a, dd = board.copy(), heads.copy(), heading.copy(), alive.copy(), death.copy()
    cand, t = [], 0
    while t < len(moves) and a.sum() >= 2:
        for i in np.flatnonzero(a):
            if nb_endgame_move(b, h, g, a, i) < 0:
                cand.append((t, int(i)))
        t = nb_step(b, h, g, a, dd, t, moves[t])
    final = nb_ranks(a, dd)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    pick = sorted(rng.choice(len(cand), min(per_game, len(cand)), replace=False)) if cand else []
    want = {}
    for t_, i_ in ([cand[c] for c in pick] if positions is None else positions):
        want.setdefault(int(t_), []).append(int(i_))
    # pass 2: search the drawn positions
    s = {k: [] for k in ("window", "visits", "q", "territory", "turn", "rider", "alive_count")}
    windows = np.zeros((1, riders, CHANNELS, window, window), np.uint8)
    done = np.zeros(1, np.bool_)
    prev = np.zeros(riders, np.int32)
    t = 0
    key = zlib.crc32(name.encode()) & 0x7FFFFFFF if key is None else key
    while t < len(moves) and alive.sum() >= 2:
        if t in want:
            nb_batch_windows(board[None], heads[None], heading[None], alive[None], done, windows)
            for i in want[t]:
                tree = new_tree(CAPACITY, _tree_seed(key, t, i))
                nb_search_net(tree, board, heads, heading, alive, i, iterations, weights, crop, 1.0, 0, None, table,
                              prev)
                child, visits, value = tree[0], tree[1], tree[2]
                v = np.array([visits[child[0, x]] if child[0, x] >= 0 else 0 for x in range(3)], np.int32)
                tot = np.array([value[child[0, x]] if child[0, x] >= 0 else 0.0 for x in range(3)])
                s["window"].append(windows[0, i].copy())
                s["visits"].append(v)
                s["q"].append((tot / np.maximum(1, v)).astype(np.float32))
                s["territory"].append(nb_leaf_value(board, heads, alive, alive, i, int(alive.sum())))
                s["turn"].append(t)
                s["rider"].append(i)
                s["alive_count"].append(int(alive.sum()))
        prev[:] = moves[t] != 0
        t = nb_step(board, heads, heading, alive, death, t, moves[t])
    n = len(s["turn"])
    if n == 0:
        return 0
    data = {k: np.array(v) for k, v in s.items()}
    data["window"] = data["window"].reshape(-1, CHANNELS, window, window).astype(np.uint8)
    data["visits"] = data["visits"].reshape(-1, 3).astype(np.int32)
    data["q"] = data["q"].reshape(-1, 3).astype(np.float32)
    data["territory"] = data["territory"].astype(np.float32)
    for k in ("turn", "rider", "alive_count"):
        data[k] = data[k].astype(np.int32)
    data["iterations"] = np.full(n, iterations, np.int32)
    data["kind"] = np.full(n, FULL, np.int8)
    data["value"] = ((riders - final[data["rider"]]) / max(1, riders - 1)).astype(np.float32)
    data.update(moves=moves.astype(np.int8), final_ranks=final, obstacles=np.zeros((N, N), np.bool_),
                start_heads=s0h.astype(np.int32), start_heading=s0g.astype(np.int8), seed=np.int64(seed or 0),
                net=np.str_(NET), puct=np.float64(1.0), opponents=np.int64(0), straight=np.str_(table_path),
                straight_kind=np.str_("table"), source=np.str_(name))
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, dst)
    return n


def _one(job):
    return one(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--per-game", type=int, default=300)
    ap.add_argument("--iterations", type=int, default=800)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(*g, a.out, a.per_game, a.iterations) for p in a.games for g in games_of(p)]
    if a.workers == 1:
        counts = [_one(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as pool:
            counts = list(pool.map(_one, jobs, chunksize=1))
    print(f"{len(jobs)} games, {sum(counts)} positions written", flush=True)


if __name__ == "__main__":
    main()
