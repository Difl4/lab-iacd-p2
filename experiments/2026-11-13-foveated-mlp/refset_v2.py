"""Reference set v2 (13 Nov, Tiago: judge a move by whether it is shown worse, not by matching one pick): the positions of
refset.py's files searched again, two independent searches of REF iterations each (net1, table opponents exactly as the
game was generated), storing every root move's VISITS and VALUE (its mean leaf value). From these a move passes when its
value is not clearly below the best move's, the tolerance measured from the two searches' disagreement (score_v2.py).

    python refset_v2.py OUT_DIR REFSET_FILES... [--ref 51200 --workers 7]
"""
import argparse, os
import numpy as np
from agents.mcts.standard import load_net, read_table
from agents.mcts.optimized import nb_search_net, new_tree
from agents.mcts.train.table import wall_blind


def root(tree):
    child, visits, value = tree[0], tree[1], tree[2]
    v = np.array([visits[child[0, a]] if child[0, a] >= 0 else 0 for a in range(3)], np.int64)
    w = np.array([value[child[0, a]] if child[0, a] >= 0 else 0.0 for a in range(3)])
    return v, np.where(v > 0, w / np.maximum(1, v), np.nan)


def one(path, out, ref):
    dst = os.path.join(out, os.path.basename(path))
    if os.path.exists(dst):
        return
    r = np.load(path)
    d = np.load(str(r["source"]))
    crop, weights = load_net(str(d["net"]))
    table = read_table(str(d["straight"]))
    if str(d["straight_kind"]) == "wall_blind":
        table = wall_blind(table)
    puct, opponents = float(d["puct"]), int(d["opponents"])
    vis, val = [], []
    for k in range(len(r["turn"])):
        board, heads, heading = r["board"][k].copy(), r["heads"][k].copy(), r["heading"][k].copy()
        alive, prev, i, turn = r["alive"][k].copy(), r["prev"][k].copy(), int(r["rider"][k]), int(r["turn"][k])
        vv, qq = [], []
        for s in range(2):
            tree = new_tree(1 << 16, 5_000_011 * (s + 1) + 7_919 * ref + 131 * turn + i)
            nb_search_net(tree, board, heads, heading, alive, i, ref, weights, crop, puct, opponents, None, table, prev)
            v, q = root(tree)
            vv.append(v); qq.append(q)
        vis.append(vv); val.append(qq)
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, visits=np.array(vis), value=np.array(val), ref=np.int64(ref), source=np.str_(path))
    os.replace(tmp, dst)
    print(f"{dst}: {len(vis)} positions", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", type=int, default=51_200)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.workers == 1:
        for f in a.files:
            one(f, a.out, a.ref)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(one, a.files, [a.out] * len(a.files), [a.ref] * len(a.files)))
