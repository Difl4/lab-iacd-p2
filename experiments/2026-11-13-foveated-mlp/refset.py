"""A held-out reference set: positions of the loop's games (net1's search, 800 iterations, table opponents exactly as
generated), each searched twice at REF iterations with different seeds, the full position stored so that any net
(window or whole-board) can be scored on it. Per game HARD positions (the stored 800-iteration move differs from
net1's own first choice) and RANDOM ones (any searched decision with a choice, drawn without looking at any net).

    python refset.py OUT GAME_FILES... [--hard 10 --random 5 --ref 51200 --workers 7]

One file per game (OUT/<gen>_<game>.npz), resumable. A position's reference move is trusted where the two searches
agree (refs_agree)."""
import argparse, os, time
import numpy as np
from agents.mcts.standard import load_net, read_table
from agents.mcts.optimized import nb_search_net, new_tree
from agents.mcts.train.table import wall_blind
from agents.mcts.train.generate import _tree_seed
from tron.engine import TronGame
from tron.encoding import from_game
from tron.optimized.batch import TRAILS
from tron.optimized.rules import nb_step

FULL = 2


def first_choice(net, window, alive_count):
    crop, (w0, b0, w1, b1, wp, bp, wv, bv) = net
    lo = (window.shape[-1] - crop) // 2
    x = np.concatenate([window[:, :, lo:lo + crop, lo:lo + crop].reshape(len(window), -1).astype(np.float32),
                        (alive_count / 17.0).astype(np.float32)[:, None]], axis=1)
    z = np.maximum(0, np.maximum(0, x @ w0 + b0) @ w1 + b1)
    return z @ wp + bp


def root_visits(tree):
    child, visits = tree[0], tree[1]
    return np.array([visits[child[0, a]] if child[0, a] >= 0 else 0 for a in range(3)], np.int64)


def one_game(path, out, a):
    dst = os.path.join(out, os.path.basename(os.path.dirname(os.path.dirname(path))) + "_" + os.path.basename(path))
    if os.path.exists(dst):
        return
    d = np.load(path)
    seed = int(d["seed"])
    net = load_net(str(d["net"]))
    crop, weights = net
    keep = np.flatnonzero((d["kind"] == FULL) & (d["iterations"] >= 800))
    w = d["window"][keep]
    c = w.shape[-1] // 2
    legal = np.stack([w[:, TRAILS, c - 1, c] == 0, w[:, TRAILS, c, c - 1] == 0, w[:, TRAILS, c, c + 1] == 0], axis=1)
    choice = legal.sum(1) >= 2
    keep, w, legal = keep[choice], w[choice], legal[choice]
    stored = d["visits"][keep].argmax(1)
    pick = np.where(legal, first_choice(net, w, d["alive_count"][keep]), -1e9).argmax(1)
    hard = pick != stored
    rng = np.random.default_rng(seed + 17)
    hard_idx = rng.choice(np.flatnonzero(hard), min(a.hard, int(hard.sum())), replace=False)
    rest = np.setdiff1d(np.arange(len(keep)), hard_idx)
    rand_idx = rng.choice(rest, min(a.random, len(rest)), replace=False)
    chosen = sorted([(int(j), "hard") for j in hard_idx] + [(int(j), "random") for j in rand_idx],
                    key=lambda x: d["turn"][keep[x[0]]])
    table = read_table(str(d["straight"]))
    if str(d["straight_kind"]) == "wall_blind":
        table = wall_blind(table)
    puct, opponents = float(d["puct"]), int(d["opponents"])
    moves = d["moves"].astype(np.int32)
    riders = moves.shape[1]
    board, heads, heading, alive, death = from_game(TronGame(n_riders=riders, size=128, seed=seed))
    board |= d["obstacles"]
    prev = np.zeros(riders, np.int32)
    rec = {k: [] for k in ("turn", "rider", "set", "hard", "stored", "stored_visits", "net1", "ref_visits", "replayed",
                           "board", "heads", "heading", "alive", "prev", "window", "alive_count", "value", "seconds")}
    t = 0
    for j, kind in chosen:
        turn, i = int(d["turn"][keep[j]]), int(d["rider"][keep[j]])
        while t < turn:
            prev[:] = moves[t] != 0
            t = nb_step(board, heads, heading, alive, death, t, moves[t])
        tree = new_tree(1 << 16, _tree_seed(seed, turn, i))            # the generator's own search: the replay check
        nb_search_net(tree, board, heads, heading, alive, i, int(d["iterations"][keep[j]]), weights, crop, puct,
                      opponents, None, table, prev)
        rec["replayed"].append(bool((root_visits(tree) == d["visits"][keep[j]]).all()))
        vis = []
        t0 = time.perf_counter()
        for s in range(2):
            tree = new_tree(1 << 16, 1_000_003 * (s + 1) + 7_919 * a.ref + 131 * turn + i)
            nb_search_net(tree, board, heads, heading, alive, i, a.ref, weights, crop, puct, opponents, None, table,
                          prev)
            vis.append(root_visits(tree))
        rec["seconds"].append(time.perf_counter() - t0)
        rec["turn"].append(turn); rec["rider"].append(i); rec["set"].append(kind); rec["hard"].append(bool(hard[j]))
        rec["stored"].append(int(stored[j])); rec["stored_visits"].append(d["visits"][keep[j]])
        rec["net1"].append(int(pick[j])); rec["ref_visits"].append(vis)
        rec["board"].append(board.copy()); rec["heads"].append(heads.copy()); rec["heading"].append(heading.copy())
        rec["alive"].append(alive.copy()); rec["prev"].append(prev.copy()); rec["window"].append(w[j])
        rec["alive_count"].append(int(d["alive_count"][keep[j]])); rec["value"].append(float(d["value"][keep[j]]))
    res = {k: np.asarray(v) for k, v in rec.items()}
    res["ref"] = np.int64(a.ref)
    res["source"] = np.str_(path)
    res["refs_agree"] = res["ref_visits"][:, 0].argmax(1) == res["ref_visits"][:, 1].argmax(1)
    res["reference"] = res["ref_visits"].sum(1).argmax(1)
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, dst)
    print(f"{dst}: {len(chosen)} positions, refs agree {res['refs_agree'].mean():.2f}, replayed {res['replayed'].mean():.2f}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--hard", type=int, default=10)
    ap.add_argument("--random", type=int, default=5)
    ap.add_argument("--ref", type=int, default=51_200)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.workers == 1:
        for g in a.games:
            one_game(g, a.out, a)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(one_game, a.games, [a.out] * len(a.games), [a] * len(a.games)))
