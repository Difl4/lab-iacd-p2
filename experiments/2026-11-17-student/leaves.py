"""Leaves as the search makes them, and the root CNN's context at them (18 Nov). From a stored 128x128 position (the
root, rider i), play k turns ahead, k drawn from the depths of the search's tree nodes (median 11, 90th percentile
30, measured on stored positions): rider i moves uniformly among its free moves (bad ones too: the tree tries
them), every other rider by main's opponent table (P(straight | previous move, free moves, wall ahead):
agents/mcts/weights/straight_staff_open.json, as play() uses it). A leaf where rider i died is dropped.

For each root and its leaves, three contexts of rider i (contexts.py's 78 numbers):
  stale   the root's context, as the student gets it in the tree today
  reread  the root CNN's per-cell maps averaged over the LEAF's territory and read at the LEAF's head
  true    the CNN run on the leaf itself (what the context would be if it could be afforded there)

    python leaves.py OUT.npz --roots 600 --per-root 8 [--split test|train]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(REPO), str(DEPS / "2026-11-10-root-cnn"), str(HERE.parent / "2026-11-08-board-variants")]

import contexts as C  # noqa: E402
from agent import SLOTS, position_of  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
N = 128
TABLE = REPO / "agents/mcts/weights/straight_staff_open.json"
from depths import DEPTH_P, DEPTHS  # noqa: E402,F401 - the measured node depths (branch.py imports them from here)


def table():
    t = np.zeros((2, 2, 5))
    for key, p in json.loads(TABLE.read_text())["table"].items():
        prev, nfree, bucket = (int(x) for x in key.split(","))
        t[prev, nfree - 2, bucket - 1] = p
    return t


def wall_bucket(board, r, c, h):
    d = 0
    while d < 9 and board[(r + DR[h] * (d + 1)) % N, (c + DC[h] * (d + 1)) % N] == 0:
        d += 1
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


def free_moves(board, r, c, h):
    return [m for m in range(3) if board[(r + DR[(h + TURN[m]) % 4]) % N, (c + DC[(h + TURN[m]) % 4]) % N] == 0]


def simulate(board, heads, heading, alive, who, prev, me, k, tab, rng):
    """k turns from the arrays (17 slots); None when `me` dies. Returns the leaf's (board, who, heads, heading, alive)."""
    b, hd, hg, al, w = board.copy(), heads.astype(np.int32).copy(), heading.astype(np.int8).copy(), alive.copy(), who.copy()
    death = np.full(SLOTS, -1, np.int32)
    pv = prev.copy()
    for _ in range(k):
        moves = np.zeros(SLOTS, np.int32)
        for j in np.flatnonzero(al):
            fm = free_moves(b, int(hd[j, 0]), int(hd[j, 1]), int(hg[j]))
            if not fm:
                continue
            if j == me:
                moves[j] = fm[rng.integers(len(fm))]
            elif len(fm) > 1 and fm[0] == 0:
                p = tab[pv[j], len(fm) - 2, wall_bucket(b, int(hd[j, 0]), int(hd[j, 1]), int(hg[j]))]
                moves[j] = 0 if rng.random() < p else fm[1 + rng.integers(len(fm) - 1)]
            else:
                moves[j] = fm[rng.integers(len(fm))]
        was = al.copy()
        nb_step(b, hd, hg, al, death, 0, moves)
        for j in np.flatnonzero(was & al):
            w[hd[j, 0], hd[j, 1]] = j
            pv[j] = 0 if moves[j] == 0 else 1
        if not al[me]:
            return None
        if al.sum() < 2:
            break
    return b, w, hd.astype(np.int64), hg.astype(np.int64), al


def roots(split, n, rng):
    """(game file, turn, rider) from games with a stored context, the split by the game's seed (train.load's rule);
    the rider not yet sealed off at t (18 Nov: late roots had every rider sealed, nothing left to search)."""
    have = sorted(Path(H, "student/ctx_run5").glob("*.npz"))
    out = []
    for p in rng.permutation(have):
        d = np.load(Path(H, "rootcnn/games", p.name))
        s = int(d["seed"]) % 10
        if (split == "test") != (s == 0) or (split == "train" and s == 1):
            continue
        T = len(d["alive"]) - 1
        for _ in range(3):
            t = int(rng.integers(10, max(11, T - 40)))
            al = np.flatnonzero(d["alive"][t])
            if len(al) < 3:
                continue
            i = int(rng.choice(al))
            board, _, heads, _, alive, _ = state_at(d, t)
            if nb_isolated(board, heads.astype(np.int32), alive, i):
                continue                                   # sealed off already: the search does not run there
            out.append((p.name, t, i))
        if len(out) >= n:
            break
    return out[:n]


def state_at(d, t):
    lg = d["laid"]
    board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
    who = np.where((lg >= 0) & (lg <= t), d["who"], -1).astype(np.int8)
    heads, heading, alive = d["heads"][t].astype(np.int64), d["heading"][t].astype(np.int64), d["alive"][t].copy()
    prev = (d["heading"][t] != d["heading"][max(0, t - 1)]).astype(np.int64)        # turned on the last move
    return board, who, heads, heading, alive, prev


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--roots", type=int, default=600)
    ap.add_argument("--per-root", type=int, default=8)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tab = table()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, feats = C.load(a.model, dev)
    rows = {k: [] for k in ("stale", "reread", "true", "depth", "root", "rider", "leaf_cells", "root_cells")}
    for n, (name, t, i) in enumerate(roots(a.split, a.roots, rng)):
        d = np.load(Path(H, "rootcnn/games", name))
        board, who, heads, heading, alive, prev = state_at(d, t)
        root = position_of(board, who, heads, heading, alive)
        maps = C.forward_maps([root], model, feats, dev)
        stale = C.aggregate(maps, [root], dev)[0, i]
        leaves = []
        for _ in range(a.per_root):
            k = int(rng.choice(DEPTHS, p=DEPTH_P))
            leaf = simulate(board, heads, heading, alive, who, prev, i, k, tab, rng)
            if leaf is not None:
                leaves.append((k, position_of(*leaf)))
        if not leaves:
            continue
        lp = [x for _, x in leaves]
        true = C.context_rows(lp, model, feats, dev)[:, i]
        reread = C.aggregate(tuple(m.expand(len(lp), *m.shape[1:]) for m in maps), lp, dev)[:, i]
        for (k, x), tv, rv in zip(leaves, true, reread):
            rows["stale"].append(stale); rows["reread"].append(rv); rows["true"].append(tv); rows["depth"].append(k)
            rows["root"].append(n); rows["rider"].append(i)
            rows["leaf_cells"].append(int((x["owner"] == i).sum())); rows["root_cells"].append(int((root["owner"] == i).sum()))
        if n % 50 == 0:
            print(f"{n} roots, {len(rows['true'])} leaves", flush=True)
    np.savez(a.out, **{k: np.array(v) for k, v in rows.items()})
    print("DONE", len(rows["true"]), "leaves")


if __name__ == "__main__":
    main()
