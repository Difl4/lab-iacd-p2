"""Competition-level reference moves for the window-size comparison: contested positions from games no compared net
trained on, each searched like the tournament agent (net1 priors, opponents within 7 moved by net1, 8 trees) at a
fixed budget, several times.

    python reference.py OUT.jsonl [--positions 300] [--per-tree 4000] [--runs 4] [--source leaf-value/run1]

A position: a living rider, not sealed off, with at least 2 free moves, every TURN_STEP turns of an archived game.
The budget is fixed (8 x 4000 iterations, about what the agent searches in 1 s with the current code) so a loaded
machine slows the run instead of weakening the reference. Rerunning appends only the positions not yet done.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.mcts.optimized import nb_forest_best_move, nb_forest_search_net, new_forest  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402
from tron import archive  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

TURN_STEP = 20
TREES = 8
MOVES = ("forward", "left", "right")


def positions(source, want, seed=0):
    """Contested positions (seed, turn, rider, board, heads, heading, alive) from the source's games, sampled evenly."""
    out = []
    for row in archive.query(source=source):
        g = archive.load(row["id"])
        n = g["size"]
        board = np.zeros((n, n), np.uint8)
        heads = np.ascontiguousarray(g["starts"][:, :2], np.int32)
        heading = np.ascontiguousarray(g["starts"][:, 2], np.int8)
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(len(heads), np.bool_)
        death = np.full(len(heads), -1, np.int32)
        moves = np.asarray(g["moves"], np.int32)
        turn = 0
        while alive.sum() > 1 and turn < len(moves):
            if turn and turn % TURN_STEP == 0:
                for me in np.flatnonzero(alive):
                    free = sum(board[(heads[me, 0] + DR[(heading[me] + TURN[m]) % 4]) % n,
                                     (heads[me, 1] + DC[(heading[me] + TURN[m]) % 4]) % n] == 0 for m in range(3))
                    if free >= 2 and not nb_isolated(board, heads, alive, me):
                        out.append((row["id"], int(row["seed"]), turn, int(me), board.copy(), heads.copy(),
                                    heading.copy(), alive.copy()))
            turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(out), min(want, len(out)), replace=False))
    return [out[i] for i in pick]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--per-tree", type=int, default=4000)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--source", default="leaf-value/run1")
    a = ap.parse_args()
    crop, weights = load_net(str(REPO / "agents" / "mcts" / "weights" / "net1.npz"))
    done = set()
    if Path(a.out).exists():
        done = {(r["game"], r["turn"], r["rider"]) for r in map(json.loads, open(a.out))}
    for gid, seed, turn, me, board, heads, heading, alive in positions(a.source, a.positions):
        if (gid, turn, me) in done:
            continue
        chosen = []
        for run in range(a.runs):
            forest = new_forest(TREES, 1 << 16, 1_000_003 * run + seed + turn)
            nb_forest_search_net(forest, board, heads, heading, alive, me, a.per_tree, weights, crop, 1.0, 7)
            chosen.append(MOVES[int(nb_forest_best_move(forest))])
        with open(a.out, "a") as fh:
            fh.write(json.dumps({"game": gid, "seed": seed, "turn": turn, "rider": me, "alive": int(alive.sum()),
                                 "moves": chosen, "per_tree": a.per_tree, "trees": TREES}) + "\n")


if __name__ == "__main__":
    main()
