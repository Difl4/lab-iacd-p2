"""The facts dataset with our plug facts measured locally (agents.mcts.value.plug_facts_local), for the local plugs
value: the same games and positions as dataset.py, in its order, only the five plug columns replaced.

    python relocal.py FACTS.npz OUT.npz [--radius 30] [--every 10]

Checks the alignment on the way: the territory score recomputed at every position must equal FACTS's.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.mcts.value import BASIC, LOCAL_RADIUS, plug_facts_local, value_features  # noqa: E402
from tron import archive  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

PLUG_COLUMNS = ("region", "plug_kept", "plug_lost", "plug_dist", "plug_margin")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("facts")
    ap.add_argument("out")
    ap.add_argument("--radius", type=int, default=LOCAL_RADIUS)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    d = dict(np.load(a.facts))
    names = list(d["names"])
    cols = [names.index(c) for c in PLUG_COLUMNS]
    games = list(dict.fromkeys(d["game"]))                    # dataset.py's order
    out = d["features"].copy()
    k = 0
    for gi, gid in enumerate(games):
        g = archive.load(gid)
        n = g["size"]
        board = np.zeros((n, n), np.uint8)
        if g["obstacles"] is not None:
            board |= g["obstacles"].astype(np.uint8)
        heads = np.ascontiguousarray(g["starts"][:, :2], np.int32)
        heading = np.ascontiguousarray(g["starts"][:, 2], np.int8)
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(len(heads), np.bool_)
        death = np.full(len(heads), -1, np.int32)
        moves = np.asarray(g["moves"], np.int32)
        turn = 0
        while alive.sum() > 1 and turn < len(moves):
            if turn % a.every == 0:
                for me in np.flatnonzero(alive):
                    assert d["game"][k] == gid and d["turn"][k] == turn and d["rider"][k] == me, (k, gid, turn, me)
                    lv = value_features(board, heads, alive, me, BASIC)[0]
                    assert abs(lv - d["features"][k, 0]) < 1e-5, (k, lv, d["features"][k, 0])
                    out[k, cols] = plug_facts_local(board, heads, alive, me, a.radius)
                    k += 1
            turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
        if gi % 100 == 0:
            print(f"{gi + 1}/{len(games)} games, {k} samples", flush=True)
    assert k == len(out), (k, len(out))
    d["features"] = out
    d["plug_radius"] = np.array(a.radius)
    np.savez_compressed(a.out, **d)
    print(f"{len(games)} games, {k} samples, plug columns local within {a.radius} steps -> {a.out}")


if __name__ == "__main__":
    main()
