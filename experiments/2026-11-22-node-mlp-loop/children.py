"""Training rows for a value head that has to ORDER moves (22 Nov, Tiago: a leaf that surpasses territory): for each
labelled position of a shard and each root move the search explored (>= MIN_VISITS), the position one turn on (that
move for the rider, the other riders' moves as in the game), its value target = that move's search value. Written as a
shard fovea_train.py reads (window, alive count; no visits and kind 0, so the move-prior loss leaves these rows out
and --value-target search falls back to `value`) plus its features (fovea.py's u4 layout, the distant board in the
frame one move back, as a leaf sees it from its root). The search's move value averages over simulated opponents;
here the others move as they did: the same compromise as the student's sibling rows.

    FOVEA_LAYOUT=u4 python children.py OUT_SHARDS OUT_FEAT SHARD... [--per-game 3000 --workers 3]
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
import fovea as F  # noqa: E402
from tron.optimized.batch import CHANNELS, nb_batch_windows  # noqa: E402
from agents.mcts.optimized import nb_leaf_value  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402
from varied_shards import start  # noqa: E402

MIN_VISITS = 30


def one(path, out_shards, out_feat, per_game, window=31):
    name = "child_" + Path(path).name                 # its own name: the training folder links features by name
    if (Path(out_feat) / name).exists():
        return 0
    d = np.load(path)
    moves = d["moves"].astype(np.int32)
    riders = moves.shape[1]
    starts = (np.column_stack([d["start_heads"], d["start_heading"]]).astype(np.int32) if "start_heads" in d.files
              else None)
    board, heads, heading, alive, death = start(starts, int(d["seed"]), riders)
    if "obstacles" in d.files:
        board |= d["obstacles"].astype(board.dtype)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    rows = [k for k in range(len(d["turn"])) if (d["visits"][k] >= MIN_VISITS).sum() >= 2]
    rng.shuffle(rows)
    want = {}
    budget = per_game
    for k in rows:
        n = int((d["visits"][k] >= MIN_VISITS).sum())
        if budget < n:
            break
        want.setdefault(int(d["turn"][k]), []).append(k)
        budget -= n
    s = {k: [] for k in ("window", "value", "territory", "turn", "rider", "alive_count", "coarse", "heads")}
    windows = np.zeros((1, riders, CHANNELS, window, window), np.uint8)
    done = np.zeros(1, np.bool_)
    t = 0
    while t < len(moves) and alive.sum() >= 2 and want:
        for k in want.pop(t, []):
            i = int(d["rider"][k])
            frame = (int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))        # the root: one move back
            n0 = int(alive.sum())
            for a in range(3):
                if d["visits"][k][a] < MIN_VISITS:
                    continue
                b, h, g, al, de = board.copy(), heads.copy(), heading.copy(), alive.copy(), death.copy()
                mv = moves[t].copy()
                mv[i] = a
                nb_step(b, h, g, al, de, t, mv)
                if not al[i] or al.sum() < 2:
                    continue
                nb_batch_windows(b[None], h[None], g[None], al[None], done, windows)
                c, hd = F.features(b, h, g, al, i, False, frame)[:2]
                s["window"].append(windows[0, i].copy())
                s["value"].append(float(d["q"][k][a]))
                s["territory"].append(float(nb_leaf_value(b, h, al, al, i, n0)))   # the search's leaf there
                s["turn"].append(t + 1)
                s["rider"].append(i)
                s["alive_count"].append(int(al.sum()))
                s["coarse"].append(c)
                s["heads"].append(hd)
        t = nb_step(board, heads, heading, alive, death, t, moves[t])
    n = len(s["value"])
    if n == 0:
        return 0
    shard = dict(window=np.array(s["window"], np.uint8), value=np.array(s["value"], np.float32),
                 territory=np.array(s["territory"], np.float32),
                 turn=np.array(s["turn"], np.int32), rider=np.array(s["rider"], np.int32),
                 alive_count=np.array(s["alive_count"], np.int32), visits=np.zeros((n, 3), np.int32),
                 q=np.zeros((n, 3), np.float32), kind=np.zeros(n, np.int8), iterations=np.zeros(n, np.int32),
                 source=np.str_(str(path)))
    os.makedirs(out_shards, exist_ok=True)
    os.makedirs(out_feat, exist_ok=True)
    for dst, arrays in ((Path(out_shards) / name, shard),
                        (Path(out_feat) / name, dict(coarse=np.array(s["coarse"], np.float16),
                                                     heads=np.array(s["heads"], np.float16)))):
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, dst)
    return n


def _one(job):
    return one(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_shards")
    ap.add_argument("out_feat")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--per-game", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_shards, exist_ok=True)
    os.makedirs(a.out_feat, exist_ok=True)
    jobs = [(p, a.out_shards, a.out_feat, a.per_game) for p in a.shards]
    if a.workers == 1:
        counts = [_one(j) for j in jobs]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        # spawned, not forked: a process whose Numba threads with OpenMP (the desktop's) dies when it forks
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            counts = list(pool.map(_one, jobs, chunksize=1))
    print(f"{len(jobs)} games, {sum(counts)} child rows", flush=True)


if __name__ == "__main__":
    main()
