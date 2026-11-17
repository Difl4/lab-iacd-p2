"""Training samples from real games: stored games (tron.archive) replayed, and every `every`-th turn each rider still
in the open game searched by our own search, the other riders moved by a history table with their real history.

    python -m agents.mcts.train.reanalyse --sources weekly/2026-11-09 weekly/2026-11-10 --out data/reanalysed \\
        --net agents/mcts/weights/net1.npz --ladder agents/mcts/weights/ladder_staff_r5.npz --every 4

The games of the other teams are the only positions the field we will meet really made; the generator's games are
all our own riders. Each game becomes one shard in the generator's format (generate.py), so training reads it like
any other: the search's visits are the policy target, the rider's real final place among the riders the value
target. A shard's seed is FIRST_SEED plus the game's index in the archive's order, so it never meets a generated
seed, and the held-out split (seed % test_every) holds whole games out.
"""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from agents.mcts.optimized import nb_endgame_move, nb_leaf_value, nb_search_net, new_tree
from agents.mcts.standard import history_step, load_net, new_history, read_ladder
from agents.mcts.train.generate import CAPACITY, FULL
from tron import archive
from tron.optimized.batch import CHANNELS, nb_batch_windows
from tron.optimized.rules import nb_step

FIRST_SEED = 90_000_000


def _position(g):
    n = g["size"]
    starts = np.asarray(g["starts"])
    board = np.zeros((n, n), np.uint8)
    if g.get("obstacles") is not None:
        board |= np.asarray(g["obstacles"]).astype(np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, heading


def reanalyse_game(gid, seed, net, ladder, iterations=800, every=4, window=31, puct=1.0):
    """The shard (generate.py's arrays) of one stored game: at turns 0, every, 2 every, ... each living rider with a
    choice and not yet sealed off (it would fill: generate.py's rule), searched from its own seat."""
    g = archive.load(gid)
    board, heads, heading = _position(g)
    moves = np.asarray(g["moves"], np.int32)
    riders = len(heads)
    ranks = np.asarray(g["ranks"], np.float64)
    crop, weights = load_net(net)
    table = read_ladder(ladder)
    alive = np.ones(riders, np.bool_)
    death = np.full(riders, -1, np.int32)
    hist = new_history(riders)
    done = np.zeros(1, np.bool_)
    windows = np.zeros((1, riders, CHANNELS, window, window), np.uint8)
    samples = {k: [] for k in ("window", "visits", "q", "territory", "turn", "rider", "alive_count")}
    turn = 0
    while turn < len(moves) and alive.sum() > 1:
        if turn % every == 0:
            nb_batch_windows(board[None], heads[None], heading[None], alive[None], done, windows)
            for i in np.flatnonzero(alive):
                if nb_endgame_move(board, heads, heading, alive, i) >= 0:
                    continue
                tree = new_tree(CAPACITY, seed * 7_919 + turn * 131 + int(i))
                nb_search_net(tree, board, heads, heading, alive, int(i), iterations, weights, crop, puct, 0, None,
                              None, None, table, hist)
                child, visits, value = tree[0], tree[1], tree[2]
                v = np.array([visits[child[0, a]] if child[0, a] >= 0 else 0 for a in range(3)], np.int32)
                if (v > 0).sum() < 2:                      # one move only: nothing to learn
                    continue
                total = np.array([value[child[0, a]] if child[0, a] >= 0 else 0.0 for a in range(3)])
                samples["window"].append(windows[0, i].copy())
                samples["visits"].append(v)
                samples["q"].append((total / np.maximum(1, v)).astype(np.float32))
                samples["territory"].append(nb_leaf_value(board, heads, alive, alive, int(i), int(alive.sum())))
                samples["turn"].append(turn)
                samples["rider"].append(int(i))
                samples["alive_count"].append(int(alive.sum()))
        for i in np.flatnonzero(alive):
            history_step(hist, i, int(moves[turn, i]))
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    out = {k: np.asarray(v) for k, v in samples.items()}
    count = len(out["visits"])
    out["window"] = out["window"].reshape(-1, CHANNELS, window, window).astype(np.uint8)
    out["visits"] = out["visits"].reshape(-1, 3).astype(np.int32)
    out["q"] = out["q"].reshape(-1, 3).astype(np.float32)
    out["territory"] = out["territory"].astype(np.float32)
    for k in ("turn", "rider", "alive_count"):
        out[k] = out[k].astype(np.int32)
    out["iterations"] = np.full(count, iterations, np.int32)
    out["kind"] = np.full(count, FULL, np.int8)
    out["value"] = ((riders - ranks[out["rider"]]) / (riders - 1)).astype(np.float32)
    out["moves"] = moves.astype(np.int8)
    out["game"] = np.str_(gid)
    out["source"] = np.str_(g["source"])
    out["net"] = np.str_(net)
    out["ladder"] = np.str_(ladder)
    out["seed"] = np.int64(seed)
    return out


def _one(job):
    gid, seed, out, kw = job
    path = Path(out) / f"seed_{seed:06d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():                               # resumable: a game already done is kept
        return gid, -1
    data = reanalyse_game(gid, seed, **kw)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return gid, len(data["visits"])


def games(sources):
    """(game id, shard seed) of every archived game of these sources, the seed fixed by the archive's order."""
    rows = [r for r in archive.query() if r["source"] in sources]
    order = {r["id"]: k for k, r in enumerate(archive.query())}
    return [(r["id"], FIRST_SEED + order[r["id"]]) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sources", nargs="+", required=True, help="archive sources (tron.archive)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--ladder", required=True, help="the history table the other riders move by in the search")
    ap.add_argument("--iterations", type=int, default=800)
    ap.add_argument("--every", type=int, default=4, help="search the riders at every this many turns")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    kw = dict(net=a.net, ladder=a.ladder, iterations=a.iterations, every=a.every)
    jobs = [(gid, seed, a.out, kw) for gid, seed in games(set(a.sources))]
    if a.workers == 1:
        done = map(_one, jobs)
    else:
        pool = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"))
        done = pool.map(_one, jobs)
    for gid, n in done:
        print(f"{gid}: {'kept' if n < 0 else f'{n} samples'}", flush=True)


if __name__ == "__main__":
    main()
