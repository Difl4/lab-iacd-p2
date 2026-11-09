"""Training samples from the mistake finder's robust labels (the "net1+labels" experiment).

    python labels_build.py OUT_DIR --robust FILE... --games DIR... --net NET.npz --base N [--ratio 4]

Per robust label in a game with seed % 5 != 0 (seed % 5 == 0 is held out for the blunder bank): the decisive
position with the label move, and in every escaped replay the teacher's moves (turns 1..TEACH-1 after it). A sample
is generate.py's: the rider's 31x31 window, visits = 800 on the move played (kind FULL, iterations 800). Its value is
net1's own value at that position (the label says nothing about the final rank, so the value head is not moved).
Identical (window, move) pairs are kept once, then every sample is repeated so that labels are 1 per RATIO of the
BASE normal samples. One file per source game, seed 70_000_000 + 10 * k + 1 (never in train.py's test split).
The decisive position's window is checked against the window stored in the source game.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from proof import states  # noqa: E402

TEACH = 20
WINDOW = 31
FULL_ITERATIONS = 800


def main():
    from agents.mcts.optimized import nb_leaf_value, nb_net_forward, nb_net_input
    from agents.mcts.standard import load_net
    from agents.mcts.train.generate import FULL
    from tron.optimized.features import CHANNELS, nb_rider_window
    from tron.optimized.rules import nb_step
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--robust", nargs="+", required=True)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--base", type=int, required=True, help="normal training samples the labels are mixed with")
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    crop, weights = load_net(a.net)
    files = {int(p.stem.split("_")[1]): p for d in a.games for p in Path(d).glob("seed_*.npz")}
    labels = [r for f in a.robust for r in map(json.loads, open(f))
              if r["tag"] == "robust" and r["seed"] % 5 != 0 and r["seed"] in files]
    labels = labels[:a.limit] if a.limit else labels
    by_game = {}
    checked = 0

    def sample(board, heads, heading, alive, me, move, turn):
        win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
        nb_rider_window(board, heads, heading, alive, me, win)
        _, v = nb_net_forward(weights, nb_net_input(board, heads, heading, alive, me, crop))
        visits = np.zeros(3, np.int32)
        visits[move] = FULL_ITERATIONS
        n = int(alive.sum())
        return dict(window=win, visits=visits, q=np.zeros(3, np.float32), territory=float(nb_leaf_value(board, heads, alive, alive, me, n)),
                    turn=turn, rider=me, alive_count=n, iterations=FULL_ITERATIONS, kind=FULL, value=float(v))

    for lab in labels:
        with np.load(files[lab["seed"]]) as d:
            mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
            stored = {(int(t), int(r)): w for t, r, w in zip(d["turn"], d["rider"], d["window"])}
        rec = {"players": ["loop"] * 17, "size": 128, "seed": lab["seed"], "moves": mv}
        snaps, _ = states(rec)
        me, t0 = lab["rider"], lab["mistake_turn"]
        out = by_game.setdefault(lab["seed"], {})
        board, heads, heading, alive = (x.copy() for x in snaps[t0])
        s = sample(board, heads, heading, alive, me, lab["label"], t0)
        if (t0, me) in stored:
            assert np.array_equal(stored[(t0, me)], s["window"]), f"window mismatch seed {lab['seed']} turn {t0}"
            checked += 1
        out[(s["window"].tobytes(), lab["label"])] = s
        for run in lab["runs"]:
            if not run["escaped"]:
                continue
            board, heads, heading, alive = (x.copy() for x in snaps[t0])
            death = np.full(17, -1, np.int32)
            turn = t0
            for k, codes in enumerate(run["moves"]):
                if not alive[me]:
                    break
                moves = np.array(["FLR".index(c) if c in "FLR" else 0 for c in codes], np.int32)
                if 1 <= k < TEACH:
                    s = sample(board, heads, heading, alive, me, int(moves[me]), turn)
                    out[(s["window"].tobytes(), int(moves[me]))] = s
                turn = nb_step(board, heads, heading, alive, death, turn, moves)
    unique = sum(len(v) for v in by_game.values())
    repeat = max(1, round(a.base / a.ratio / max(1, unique)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k, (seed, items) in enumerate(sorted(by_game.items())):
        rows = list(items.values()) * repeat
        arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
        for key, dt in (("window", np.uint8), ("visits", np.int32), ("q", np.float32), ("territory", np.float32),
                        ("turn", np.int32), ("rider", np.int32), ("alive_count", np.int32), ("iterations", np.int32),
                        ("kind", np.int8), ("value", np.float32)):
            arrays[key] = arrays[key].astype(dt)
        np.savez_compressed(Path(a.out) / f"seed_{70_000_000 + 10 * k + 1}.npz", source_seed=seed, repeat=repeat, **arrays)
    print(json.dumps({"labels": len(labels), "games": len(by_game), "unique_samples": unique, "repeat": repeat,
                      "label_samples": unique * repeat, "base": a.base, "windows_checked": checked}))


if __name__ == "__main__":
    main()
