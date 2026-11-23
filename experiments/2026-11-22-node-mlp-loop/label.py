"""The loop's labels: positions of stored games (tron.evaluate .json with moves, or archive .npz), each searched by the
TEACHER, the generation's agent as it plays (agent.py): net1's priors at the root blended with the MLP's at the sharp
opening's strength k_at(turn), the MLP's priors at every node below (optimized.nb_fovea_prior), the opponents by the
staff table (play()'s DEFAULT_STRAIGHT; the in-game counting left out: one search per position, no game history),
ITERATIONS iterations in one tree. Written in generate.py's shard format (as ../2026-11-13-foveated-mlp's
varied_shards.py), so fovea.py and fovea_train.py read them as they read the loop's: each root move's visits and value
(the value targets come from these), the 31x31 window, the game's moves and start.

    python label.py MLP.npz OUT_DIR GAME... [--per-game 300 --iterations 1600 --workers 3]
"""
import argparse
import os
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments" / "2026-11-13-foveated-mlp" / "fovea")]
from agents.mcts import fovea_root, sharp  # noqa: E402
from agents.mcts.optimized import (nb_endgame_move, nb_leaf_value, nb_net_input, nb_net_policy,  # noqa: E402
                                   nb_search_net, new_tree)
from agents.mcts.standard import load_net, read_table  # noqa: E402
from agents.mcts.train.generate import CAPACITY, _tree_seed  # noqa: E402
from tron.optimized.batch import CHANNELS, nb_batch_windows  # noqa: E402
from tron.optimized.rules import nb_ranks, nb_step  # noqa: E402
from varied_shards import FULL, games_of, start  # noqa: E402

N = 128
NET = REPO / "agents" / "mcts" / "weights" / "net1.npz"
TABLE = REPO / "agents" / "mcts" / "weights" / "straight_staff_open.json"


def teacher(tree, board, heads, heading, alive, i, turn, prev, iterations, net, table, mlp):
    """One labelling search of rider i, as agent.py's seat searches (one tree)."""
    crop, weights = net
    p_net = nb_net_policy(weights, nb_net_input(board, heads, heading, alive, i, crop))
    x = fovea_root.inputs(board, heads, heading, alive, i, nb_net_input(board, heads, heading, alive, i, fovea_root.CROP))
    tree[5][0] = fovea_root.blend(p_net, fovea_root.policy(mlp, x), sharp.k_at(turn, sharp.K_OPEN, sharp.K_LATE))
    nb_search_net(tree, board, heads, heading, alive, i, iterations, weights, crop, 1.0, 0, None, table, prev,
                  fovea=fovea_root.search_args(mlp, board, heads, heading, alive, i))


def one(name, starts, seed, moves, out, per_game, iterations, mlp_path, window=31):
    dst = os.path.join(out, name + ".npz")
    if os.path.exists(dst):
        return 0
    riders = moves.shape[1]
    net = load_net(str(NET))
    table = read_table(str(TABLE))
    mlp = fovea_root.load(mlp_path)
    board, heads, heading, alive, death = start(starts, seed, riders)
    s0h, s0g = heads.copy(), heading.copy()
    b, h, g, a, dd = board.copy(), heads.copy(), heading.copy(), alive.copy(), death.copy()
    cand, t = [], 0
    while t < len(moves) and a.sum() >= 2:                     # every open (turn, rider), to draw from
        for i in np.flatnonzero(a):
            if nb_endgame_move(b, h, g, a, i) < 0:
                cand.append((t, int(i)))
        t = nb_step(b, h, g, a, dd, t, moves[t])
    final = nb_ranks(a, dd)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    want = {}
    for c in (sorted(rng.choice(len(cand), min(per_game, len(cand)), replace=False)) if cand else []):
        want.setdefault(cand[c][0], []).append(cand[c][1])
    s = {k: [] for k in ("window", "visits", "q", "territory", "turn", "rider", "alive_count")}
    windows = np.zeros((1, riders, CHANNELS, window, window), np.uint8)
    done = np.zeros(1, np.bool_)
    prev = np.zeros(riders, np.int32)
    key = zlib.crc32(name.encode()) & 0x7FFFFFFF
    t = 0
    while t < len(moves) and alive.sum() >= 2:
        if t in want:
            nb_batch_windows(board[None], heads[None], heading[None], alive[None], done, windows)
            for i in want[t]:
                tree = new_tree(CAPACITY, _tree_seed(key, t, i))
                teacher(tree, board, heads, heading, alive, i, t, prev, iterations, net, table, mlp)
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
                net=np.str_(str(NET)), puct=np.float64(1.0), opponents=np.int64(0), straight=np.str_(str(TABLE)),
                straight_kind=np.str_("table"), source=np.str_(name), teacher_mlp=np.str_(str(mlp_path)))
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, dst)
    return n


def _one(job):
    return one(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlp")
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--per-game", type=int, default=300)
    ap.add_argument("--iterations", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(*g, a.out, a.per_game, a.iterations, a.mlp) for p in a.games for g in games_of(p)]
    if a.workers == 1:
        counts = [_one(j) for j in jobs]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        # spawned, not forked: a process whose Numba threads with OpenMP (the desktop's) dies when it forks
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            counts = list(pool.map(_one, jobs, chunksize=1))
    print(f"{len(jobs)} games, {sum(counts)} positions written", flush=True)


if __name__ == "__main__":
    main()
