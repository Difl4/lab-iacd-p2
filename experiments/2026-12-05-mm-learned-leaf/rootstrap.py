"""RootStrap (Veness, Silver, Uther & Blair 2009, "Bootstrapping from Game Tree Search"): label each position of a
dataset.py file with the value mm_brs_value's own search gives it, `depth` rounds deep, with the leaf being trained.

    python rootstrap.py results/data_d1.npz results/games_d1.jsonl --value results/nets/v1.npz --depth 2 \
        --out results/data_rs1.npz [--games 600] [--workers 8]

The search is mm_brs_value's at a fixed depth, from the rider's own point of view, exactly as its policy builds it
(us first, every living opponent, nearest first). Its value is on the leaf's scale (our place among the riders alive
at the position), so it is a target for the same net: fit.py --target search. A won search (+WIN: every opponent
dies within the depth while we live) is 1, a lost one (-WIN: we die) 0. A rider already sealed off is not searched
(its agent plays the fill): its target stays the final place. Only the first --games games of the dataset (training
and held-out alike) are labelled; the output keeps just their rows.
"""

import argparse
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


def init(value, depth):
    os.environ["MM_VALUE"] = value
    global DEPTH
    DEPTH = depth


def label_game(args):
    g, wanted, every = args
    from dataset import positions
    from agents.mm_brs_value import search as mm
    from agents.mm_paranoid.search import nearest_opponents
    from tron.optimized.fill import nb_isolated
    out = {}
    saved = mm.base.deadline
    mm.base.deadline = np.inf
    for turn, me, board, heads, heading, alive in positions(g, every):
        if (turn, me) not in wanted:
            continue
        heads = heads.astype(np.int32)
        if nb_isolated(board, heads, alive, me):
            continue
        team = nearest_opponents(heads, alive, me, board.shape[0], len(alive))
        riders = [me, *team]
        others = [i for i in range(len(alive)) if alive[i] and i not in riders]
        state = (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), heads[others])
        mm.clear()
        v = 0.0
        for d in range(1, DEPTH + 1):          # iterative deepening, as the policy (it orders the deeper search)
            _, v = mm.search(state, d)
            if abs(v) >= mm.base.WIN:
                break
        out[(turn, me)] = 1.0 if v >= mm.base.WIN else 0.0 if v <= -mm.base.WIN else float(v)
    mm.base.deadline = saved
    return g["seed"], out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--value", required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games-count", "--n", dest="n", type=int, default=600)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = dict(np.load(a.data))
    from dataset import read_games
    order = list(dict.fromkeys(d["seed"].tolist()))[: a.n]
    chosen = set(order)
    rows = {}
    for i, (s, t, r) in enumerate(zip(d["seed"], d["turn"], d["rider"])):
        if int(s) in chosen:
            rows.setdefault(int(s), {})[(int(t), int(r))] = i
    jobs = [(g, set(rows[g["seed"]]), a.every) for g in read_games(a.games) if g["seed"] in chosen]
    search = d["target"].astype(np.float32).copy()          # sealed riders keep the final place
    searched = np.zeros(len(search), bool)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.value, a.depth)) as pool:
        for k, (seed, labels) in enumerate(pool.map(label_game, jobs)):
            for key, v in labels.items():
                i = rows[seed][key]
                search[i], searched[i] = v, True
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} games, {time.time() - t0:.0f} s", flush=True)
    keep = np.isin(d["seed"], list(chosen))
    out = {k: v[keep] for k, v in d.items()}
    out["search"], out["searched"] = search[keep], searched[keep]
    np.savez_compressed(a.out, **out)
    s, y = out["search"][out["searched"]], out["target"][out["searched"]]
    summary = {"data": a.data, "value": a.value, "depth": a.depth, "games": len(jobs), "rows": int(keep.sum()),
               "searched": int(out["searched"].sum()), "seconds": round(time.time() - t0),
               "search_vs_final_error": round(float(np.mean((s - y) ** 2)), 5)}
    print(json.dumps(summary))
    with open(HERE / "results" / "rootstrap.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
