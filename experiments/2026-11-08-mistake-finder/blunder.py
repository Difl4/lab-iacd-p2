"""Blunder bank: do our nets still walk into the traps the mistake finder found? Robust labels only.

    python blunder.py OUT.jsonl --robust FILE... --games DIR... --nets NAME=PATH ... --workers 9

For every robust label (an escape that held against strong opponents): the position at the decisive turn and
BACK turns before it, searched by each net with its tournament settings (opponents within 7 cells moved by it,
one tree) for ITERATIONS (about 1 s on one core), SEEDS seeds; the move it picks is stored, and at the decisive
turn compared with the label. "no net" is the plain search.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from proof import DIRS, NAMES, states  # noqa: E402

ITERATIONS = 4000
SEEDS = 2
BACK = (0, 5, 10)


def one(args):
    lab, path, nets = args
    os.environ.update(MCTS_THREADS="1", MCTS_PUCT="1.0", MCTS_ITERATIONS=str(ITERATIONS))
    from agents.mcts import play as P
    with np.load(path) as d:
        mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
    rec = {"players": ["loop net"] * 17, "size": 128, "max_turns": 2000, "seed": lab["seed"], "moves": mv}
    snaps, _ = states(rec)
    me, t0 = lab["rider"], lab["mistake_turn"]
    out = {k: lab[k] for k in ("seed", "rider", "mistake_turn", "label", "played", "seal", "before_seal", "tag")}
    out["moves"] = {}
    for back in BACK:
        t = t0 - back
        if t < 0 or not snaps[t][3][me]:
            continue
        board, heads, heading, alive = snaps[t]
        others = [j for j in np.flatnonzero(alive) if j != me]
        obs = (board, (int(heads[me, 0]), int(heads[me, 1]), DIRS[heading[me]]),
               [(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others])
        for name, net in nets.items():
            os.environ["MCTS_NET"] = net
            os.environ["MCTS_OPPONENTS"] = "7" if net else "0"
            picks = []
            for s in range(SEEDS):
                P._seed = lambda h, b, s=s: 7_919 * (s + 1) + int(b.sum())
                P._reuse["tree"] = None
                picks.append(NAMES.index(P.play(obs[0].copy(), obs[1], obs[2])))
            out["moves"][f"{name}@-{back}"] = picks
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--robust", nargs="+", required=True)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--nets", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    nets = dict(n.split("=", 1) for n in a.nets)
    files = {int(p.stem.split("_")[1]): p for d in a.games for p in Path(d).glob("seed_*.npz")}
    labels = [r for f in a.robust for r in map(json.loads, open(f)) if r["tag"] == "robust" and r["seed"] in files]
    labels = labels[:a.limit] if a.limit else labels
    print(f"{len(labels)} robust labels", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for k, r in enumerate(ex.map(one, [(lab, str(files[lab["seed"]]), nets) for lab in labels])):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k + 1}/{len(labels)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
