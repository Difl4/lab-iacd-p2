"""The soft version of the safety check: lower the root prior of moves that cut our reachable space below RATIO of
the best move's, then search as the tournament agent does (net1, 8 trees x 4000 iterations, opponents within 7 by
net1). The search can still choose a cutting move if it finds it best.

    python root_prior.py [--ratio 0.5] [--factors 1 0.5 0.2]

On the mistake finder's 40 confirmed escapes (does the search now play the escape?) and the window-size experiment's
150 positions (does it still play the tournament agent's move?). Factor 1 is the plain search.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE), str(HERE.parent / "2026-11-10-window-size")]
from agents.mcts.optimized import nb_forest_best_move, nb_forest_search_net, nb_net_input, nb_net_policy, new_forest  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402
from tron import archive  # noqa: E402
from veto import MOVES, reach, replay  # noqa: E402

TREES, PER_TREE = 8, 4000


def search(board, heads, heading, alive, me, weights, crop, cells, ratio, factor, seed):
    forest = new_forest(TREES, 1 << 16, seed)
    p = nb_net_policy(weights, nb_net_input(board, heads, heading, alive, me, crop)).astype(np.float64)
    top = max(cells)
    for m in range(3):
        if cells[m] >= 0 and cells[m] < ratio * top:
            p[m] *= factor
    forest[5][:, 0, :] = (p / p.sum()).astype(np.float32)      # preset root priors; the search keeps them
    nb_forest_search_net(forest, board, heads, heading, alive, me, PER_TREE, weights, crop, 1.0, 7)
    return int(nb_forest_best_move(forest))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--factors", type=float, nargs="+", default=[1.0, 0.5, 0.2])
    a = ap.parse_args()
    crop, weights = load_net(str(REPO / "agents" / "mcts" / "weights" / "net1.npz"))
    cases = []
    for f in ("robust_gen1.jsonl.gz", "robust_gen2.jsonl.gz"):
        for e in map(json.loads, gzip.open(HERE.parent / "2026-11-08-mistake-finder" / "results" / f, "rt")):
            if e.get("tag") != "robust":
                continue
            source = "loop/gen_001" if e["seed"] < 2_000_000 else "loop/gen_002"
            g = archive.load(next(r for r in archive.query(source=source) if r["seed"] == e["seed"])["id"])
            board, heads, heading, alive = replay(g["starts"], g["moves"], g["size"], e["mistake_turn"])
            cases.append(("escape", (board, heads, heading, alive, e["rider"]), e["label"], e["seed"] + e["mistake_turn"]))
    from reference import positions
    ref = {(r["game"], r["turn"], r["rider"]): r for r in
           map(json.loads, open(HERE.parent / "2026-11-10-window-size" / "results" / "reference.jsonl"))}
    for gid, seed, turn, me, board, heads, heading, alive in positions("leaf-value/run1", 150):
        r = ref.get((gid, turn, me))
        if r:
            cases.append(("reference", (board, heads, heading, alive, me), MOVES.index(max(set(r["moves"]), key=r["moves"].count)),
                          seed + turn))
    out = {"ratio": a.ratio, "rows": []}
    for kind, (board, heads, heading, alive, me), target, seed in cases:
        cells = reach(board, heads, heading, me)
        row = {"kind": kind, "target": MOVES[target], "cells": cells, "cut": [c >= 0 and c < a.ratio * max(cells) for c in cells]}
        for factor in a.factors:
            row[str(factor)] = MOVES[search(board, heads, heading, alive, me, weights, crop, cells, a.ratio, factor, seed)]
        out["rows"].append(row)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"root_prior_{a.ratio}.json").write_text(json.dumps(out, indent=1))
    for kind in ("escape", "reference"):
        rows = [r for r in out["rows"] if r["kind"] == kind]
        print(f"{kind}: {len(rows)} positions, {sum(any(r['cut']) for r in rows)} with a cutting move")
        for factor in a.factors:
            hit = sum(r[str(factor)] == r["target"] for r in rows)
            print(f"   root prior of cutting moves x {factor}: plays the {'escape' if kind == 'escape' else 'agent move'} in {hit}/{len(rows)}")


if __name__ == "__main__":
    main()
