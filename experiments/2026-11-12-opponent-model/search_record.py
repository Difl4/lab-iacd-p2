"""Every search of a real game, recorded: where each of our agents' search went on the board, move by move.

    python search_record.py SEED [SEED ...] [--source opponent-model/count16] [--out results/search_SEED.json]

A game of the counting sessions is replayed turn by turn. At each turn every seat of ours that play() was asked
for (alive, not yet sealed off) searches again exactly as in the game: the same entry's settings
(arena/run_sessions.sh), the same opponent memory (play.opponents_model, called in the same order), 800 iterations
in one tree seeded from the position (play._seed). The search is `search_recorded`, the agent's compiled search
(agents.mcts.optimized.nb_search_net) with one addition: after every simulated turn, +1 on the cell each living rider
entered. So a cell's count is how many times the search put a rider (us or a simulated opponent) there. The
replayed search must choose the move the game recorded for that seat; the file says how many did.

Output per turn and seat, two layers: `own`, the cells our rider's simulated moves entered (its own tree), and `opp`,
the cells the simulated opponents entered; each cell reached in at least MIN_SHARE of the iterations, with a level
1-8 (log scale of the count against the iterations). report.py draws one agent's two layers at a time.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

ITERATIONS, MIN_SHARE, LEVELS = 800, 0.01, 8
ENTRY = {"radius7": "MCTS_NET", "table": "MCTS_NET_B", "table+prev": "MCTS_NET_C", "counting": "MCTS_NET_D",
         "counting+carry": "MCTS_NET_E"}


def session_env():
    """arena/run_sessions.sh's settings for our five entries."""
    n1 = str(REPO / "agents" / "mcts" / "weights" / "net1.npz")
    t = str(REPO / "agents" / "mcts" / "weights" / "straight_staff_open.json")
    for k in ("MCTS_NET", "MCTS_COUNT", "MCTS_CARRY", "MCTS_PREV"):
        os.environ.pop(k, None)
    os.environ.update({"MCTS_STRAIGHT": "", "MCTS_OPPONENTS": "7", "MCTS_THREADS": "1", "MCTS_PUCT": "1.0",
                       "MCTS_ITERATIONS": str(ITERATIONS), "MCTS_PROBE": "0"})
    for x in "BCDE":
        os.environ.update({f"MCTS_NET_{x}": n1, f"MCTS_OPPONENTS_{x}": "0", f"MCTS_STRAIGHT_{x}": t})
    os.environ.update({"MCTS_PREV_B": "0", "MCTS_COUNT_D": "20", "MCTS_COUNT_E": "20", "MCTS_CARRY_E": "40"})


session_env()

from agents.mcts import play  # noqa: E402
from agents.mcts.optimized import (NODES, ITERATIONS as ITER_SLOT, nb_death_value, nb_leaf_value,  # noqa: E402
                                   nb_nearest_reachable, nb_net_input, nb_net_policy, nb_opponent_moves,
                                   nb_opponent_moves_net, nb_select, nb_select_puct)
from tron import archive  # noqa: E402
from tron.optimized._jit import njit  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402


@njit
def search_recorded(tree, board, heads, heading, alive, me, iterations, weights, crop, puct, opponents, straight,
                    prev, counts):
    """agents.mcts.optimized.nb_search_net without the learned value, plus counts[rider, cell] += 1 for every
    living rider after every simulated turn (test_search_record.py: the tree is the original's)."""
    child, visits, value, meta, rng, prior = tree
    capacity = child.shape[0]
    R = alive.shape[0]
    n = board.shape[0]
    n0 = int(alive.sum())
    b, hd, hg = board.copy(), heads.copy(), heading.copy()
    al = alive.copy()
    death = np.full(R, -1, np.int32)
    moves = np.zeros(R, np.int32)
    path = np.zeros(capacity + 1, np.int64)
    chosen = np.zeros(R, np.bool_)
    radius = opponents
    if opponents < 0:
        chosen = nb_nearest_reachable(board, heads, alive, me, -opponents)
        radius = -1
    root_prev = np.zeros(R, np.int32)
    if prev is not None:
        root_prev[:] = prev
    pv = root_prev.copy()
    for _ in range(iterations):
        b[:] = board
        hd[:] = heads
        hg[:] = heading
        al[:] = alive
        death[:] = -1
        pv[:] = root_prev
        turn, node, length = 0, 0, 1
        path[0] = 0
        v = 0.0
        while True:
            if puct > 0:
                if prior[node, 0] < 0:
                    p = nb_net_policy(weights, nb_net_input(b, hd, hg, al, me, crop))
                    prior[node] = p
                a = nb_select_puct(child, visits, value, prior, node, puct)
            else:
                a = nb_select(child, visits, value, node)
            if opponents != 0 or straight is not None:
                nb_opponent_moves_net(b, hd, hg, al, me, rng, moves, weights, crop, radius, chosen, straight, pv)
            else:
                nb_opponent_moves(b, hd, hg, al, me, rng, moves)
            moves[me] = a
            turn = nb_step(b, hd, hg, al, death, turn, moves)
            for i in range(R):
                if al[i]:
                    counts[i, hd[i, 0] * n + hd[i, 1]] += 1
            for i in range(R):
                pv[i] = 0 if moves[i] == 0 else 1
            nxt = child[node, a]
            leaf = nxt < 0
            if leaf and meta[NODES] < capacity:
                nxt = meta[NODES]
                meta[NODES] += 1
                child[node, a] = nxt
            if nxt >= 0:
                node = nxt
                path[length] = node
                length += 1
            if not al[me]:
                v = nb_death_value(al, death, alive, me, turn, n0)
                break
            if int(al.sum()) == 1:
                v = 1.0
                break
            if leaf:
                v = nb_leaf_value(b, hd, al, alive, me, n0)
                break
        for k in range(length):
            visits[path[k]] += 1
            value[path[k]] += v
        meta[ITER_SLOT] += 1


def view(owner, heads, heading, alive, me):
    """play()'s arrays for seat `me` (tron.engine.observation): us, then the living opponents in seat order."""
    order = [me] + [j for j in np.flatnonzero(alive) if j != me]
    return (np.ascontiguousarray(owner != 0, np.uint8), np.ascontiguousarray(heads[order], np.int32),
            np.ascontiguousarray(heading[order], np.int8), np.ones(len(order), np.bool_), order)


def one_search(entry, b, hs, hd, al, forest, counts):
    """play._play's pinned-iterations path for `entry`, recorded: (move, root visit shares)."""
    with_net = play.net(entry)
    how, prev = play.straight(entry), None
    if how is not None:
        how, prev = play.opponents_model(b, hs, hd, how, play.count(entry), entry, play.carry(entry),
                                         play.prev_known(entry))
    play.clear_forest(forest, play._seed(hs, b))
    tree = tuple(a[0] for a in forest)
    weights, crop, puct, radius = with_net
    counts[:len(hs)] = 0
    search_recorded(tree, b, hs, hd, al, 0, ITERATIONS, weights, crop, puct, radius, how, prev, counts[:len(hs)])
    child, visits = tree[0], tree[1]
    root = [int(visits[child[0, a]]) if child[0, a] >= 0 else 0 for a in range(3)]
    return int(play.best_move(forest)), root


def levels(total):
    """Cells reached in at least MIN_SHARE of the iterations, as [cell, level 1..LEVELS] (log scale; a count of
    ITERATIONS or more, every iteration, is the top level)."""
    keep = np.flatnonzero(total >= MIN_SHARE * ITERATIONS)
    top = math.log1p(ITERATIONS)
    lv = np.clip(np.ceil(np.log1p(total[keep]) / top * LEVELS), 1, LEVELS).astype(int)
    return [[int(c), int(x)] for c, x in zip(keep, lv)]


def record_game(row):
    g = archive.load(row["id"])
    n = g["size"]
    seats = {i: s for i, s in enumerate(row["seats"]) if s in ENTRY}
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    owner = np.zeros((n, n), np.int16)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    for i, (r, c) in enumerate(heads):
        owner[r, c] = i + 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    sealed = np.zeros(len(heads), np.bool_)
    play._seats.clear()
    play._field.clear()
    forest = play.new_forest(1, play.CAPACITY, 0)
    counts = np.zeros((len(heads), n * n), np.int32)
    turns, agree, searched = [], 0, 0
    turn = 0
    while turn < len(moves) and alive.sum() > 1:
        taken = np.ascontiguousarray(owner != 0, np.uint8)
        for i in np.flatnonzero(alive):
            if not sealed[i] and nb_isolated(taken, heads, alive, i):
                sealed[i] = True
        this = {}
        for me, arm in seats.items():
            if not alive[me] or sealed[me]:
                continue
            b, hs, hd, al, order = view(owner, heads, heading, alive, me)
            move, root = one_search(ENTRY[arm], b, hs, hd, al, forest, counts)
            searched += 1
            agree += move == int(moves[turn][me])
            this[str(me)] = dict(own=levels(counts[0]), opp=levels(counts[1:len(hs)].sum(0)), root=root, move=move)
        turns.append(this)
        turn = nb_step(np.ascontiguousarray(owner != 0, np.uint8), heads, heading, alive, death, turn, moves[turn])
        for i in np.flatnonzero(alive):
            owner[heads[i, 0], heads[i, 1]] = i + 1
        if turn % 50 == 0:
            print(f"  seed {row['seed']} turn {turn}: {searched} searches, {agree} chose the game's move", flush=True)
    return dict(seed=row["seed"], source=row["source"], size=n, seats=row["seats"], ranks=row["ranks"],
                starts=starts.tolist(), moves=moves[:len(turns)].tolist(), searches=turns, searched=searched,
                agree=agree, iterations=ITERATIONS, min_share=MIN_SHARE, levels=LEVELS)


def pack(rec):
    """The searches as arrays (results/search_SEED.npz): `stream` (uint16) holds, for each search and layer, its
    cells grouped by level, each group [level, count, first cell, then the gaps to the next cells]; `index` rows
    are (turn, seat, layer 0 own / 1 opponents, offset, length) into it; `root` (turn, seat, visits per move) and
    `move` (the move chosen) per search. The rest of the record (seats, moves, counts) goes to search_SEED.json."""
    stream, index, root, move = [], [], [], []
    for t, here in enumerate(rec["searches"]):
        for seat, v in here.items():
            root.append([t, int(seat), *v["root"]])
            move.append(v["move"])
            for layer, cells in enumerate((v["own"], v["opp"])):
                start = len(stream)
                by = {}
                for c, lv in cells:
                    by.setdefault(lv, []).append(c)
                for lv in sorted(by):
                    cs = sorted(by[lv])
                    stream += [lv, len(cs), cs[0]] + [b - a for a, b in zip(cs, cs[1:])]
                index.append([t, int(seat), layer, start, len(stream) - start])
    head = {k: v for k, v in rec.items() if k != "searches"}
    return head, dict(stream=np.asarray(stream, np.uint16), index=np.asarray(index, np.int32),
                      root=np.asarray(root, np.int32), move=np.asarray(move, np.int8))


def save(rec):
    head, arrays = pack(rec)
    base = HERE / "results" / f"search_{rec['seed']}"
    (base.with_suffix(".json")).write_text(json.dumps(head, separators=(",", ":")))
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    return sum(p.stat().st_size for p in (base.with_suffix(".json"), base.with_suffix(".npz")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="+", type=int)
    ap.add_argument("--source", default="opponent-model/count16")
    ap.add_argument("--repack", action="store_true", help="convert an older full JSON record to .json + .npz")
    a = ap.parse_args()
    for seed in a.seeds:
        if a.repack:
            rec = json.loads((HERE / "results" / f"search_{seed}.json").read_text())
        else:
            rec = record_game(archive.query(source=a.source, seed=seed)[0])
        size = save(rec)
        print(f"seed {seed}: {rec['searched']} searches, {rec['agree']} chose the game's move; "
              f"{size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
