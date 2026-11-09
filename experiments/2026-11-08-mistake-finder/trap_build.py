"""Trapper samples: in every "opponents closed it" event of the mistake finder, the closing move of the opponent.

    python trap_build.py OUT_DIR --mistakes FILE... --games DIR... --net NET.npz --repeat R [--limit N]

An event is a row of mistake_loop_*.jsonl with an escape found (not lost_early) and the escaping move played
(label == played): our rider played right and was sealed anyway. With seal turn s (the first state where the rider
is isolated), the closers are the opponents whose head moved, at the step s-2 -> s-1, into a cell of the rider's
region that borders the sealed region: they plugged the gap (the seal registers at s, once the head moves on).
Each closer gives one sample at state s-2: its window, visits = 800 on
its move (kind FULL), value = net1's own value (as labels_build.py). Games with seed % 5 == 0 are held out.
Other seals (the rider's own move, a closer that died, a region that merely lost its last nearby head) give no
sample and are counted. Identical (window, move) pairs are kept once, then repeated R times (labels_build.py's
repeat, so that a trapper sample weighs as much as an escape label). One file per source game, seed
71_000_000 + 10 * k + 1 (never in train.py's test split). Every event is also written to OUT_DIR/events.jsonl.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from proof import states  # noqa: E402

WINDOW = 31
FULL_ITERATIONS = 800


def main():
    from agents.mcts.optimized import nb_leaf_value, nb_net_forward, nb_net_input
    from agents.mcts.standard import load_net
    from agents.mcts.train.generate import FULL
    from tron.optimized.features import CHANNELS, nb_rider_window
    from tron.optimized.fill import nb_region
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mistakes", nargs="+", required=True)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    crop, weights = load_net(a.net)
    files = {int(p.stem.split("_")[1]): p for d in a.games for p in Path(d).glob("seed_*.npz")}
    events = [r for f in a.mistakes for r in map(json.loads, open(f))
              if not r["lost_early"] and r["label"] == r["played"]]
    held = sum(r["seed"] % 5 == 0 for r in events)
    events = [r for r in events if r["seed"] % 5 != 0]
    missing = sum(r["seed"] not in files for r in events)
    events = [r for r in events if r["seed"] in files]
    events = events[:a.limit] if a.limit else events
    count = collections.Counter()
    by_game = {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "events.jsonl", "w")

    def sample(board, heads, heading, alive, me, move, turn):
        win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
        nb_rider_window(board, heads, heading, alive, me, win)
        _, v = nb_net_forward(weights, nb_net_input(board, heads, heading, alive, me, crop))
        visits = np.zeros(3, np.int32)
        visits[move] = FULL_ITERATIONS
        n = int(alive.sum())
        return dict(window=win, visits=visits, q=np.zeros(3, np.float32),
                    territory=float(nb_leaf_value(board, heads, alive, alive, me, n)),
                    turn=turn, rider=me, alive_count=n, iterations=FULL_ITERATIONS, kind=FULL, value=float(v))

    cache = {}
    for ev in events:
        seed, me, s = ev["seed"], ev["rider"], ev["seal"]
        if seed not in cache:
            cache.clear()
            with np.load(files[seed]) as d:
                mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
            cache[seed] = (mv, *states({"players": ["loop"] * 17, "size": 128, "seed": seed, "moves": mv}))
        mv, snaps, sealed = cache[seed]
        row = {"seed": seed, "rider": me, "seal": s, "region": ev["region"]}
        if sealed.get(me, (None,))[0] != s or s < 1:
            count["seal turn differs from the replay"] += 1
            log.write(json.dumps({**row, "kind": "seal mismatch", "replay": sealed.get(me)}) + "\n")
            continue
        if s < 2:
            count["seal before turn 2"] += 1
            continue
        # A head next to the region keeps the rider "not isolated", so the cutter's head plugs the gap at s-1 and
        # the seal registers at s, when that head moves on: the closing move is the one from s-2 into the gap.
        board, heads, heading, alive = snaps[s - 2]
        _, heads1, _, alive1 = snaps[s - 1]
        board2, heads2, _, alive2 = snaps[s]
        before = nb_region(board, int(heads[me, 0]), int(heads[me, 1]))
        after = nb_region(board2, int(heads2[me, 0]), int(heads2[me, 1]))
        border = np.zeros_like(after)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            border |= np.roll(after, (dr, dc), (0, 1))
        closers = [j for j in range(len(alive)) if j != me and alive[j] and alive1[j] and alive2[j]
                   and before[int(heads1[j, 0]), int(heads1[j, 1])] and border[int(heads1[j, 0]), int(heads1[j, 1])]]
        if not closers:
            near = [j for j in range(len(alive)) if j != me and alive1[j] and border[int(heads1[j, 0]), int(heads1[j, 1])]]
            b1 = snaps[s - 1][0]
            mid = nb_region(b1, int(heads1[me, 0]), int(heads1[me, 1]))
            n = b1.shape[0]
            touch = [j for j in range(len(alive1)) if j != me and alive1[j] and any(
                mid[(int(heads1[j, 0]) + dr) % n, (int(heads1[j, 1]) + dc) % n] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))]
            kind = ("an adjacent opponent died" if any(not alive2[j] for j in near) else
                    "the head next to it was already there before s-1" if near else
                    "our own move cut the region (no trapper)" if touch else "other")
            count[kind] += 1
            log.write(json.dumps({**row, "kind": kind, "near": near}) + "\n")
            continue
        count["closed by an opponent"] += 1
        game = by_game.setdefault(seed, {})
        for j in closers:
            move = "FLR".index(mv[s - 2][j])
            smp = sample(board.copy(), heads.copy(), heading.copy(), alive.copy(), j, move, s - 2)
            game[(smp["window"].tobytes(), move)] = smp
        log.write(json.dumps({**row, "kind": "closed", "closers": closers,
                              "moves": [mv[s - 2][j] for j in closers]}) + "\n")
    unique = sum(len(v) for v in by_game.values())
    for k, (seed, items) in enumerate(sorted(by_game.items())):
        rows = list(items.values()) * a.repeat
        arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
        for key, dt in (("window", np.uint8), ("visits", np.int32), ("q", np.float32), ("territory", np.float32),
                        ("turn", np.int32), ("rider", np.int32), ("alive_count", np.int32), ("iterations", np.int32),
                        ("kind", np.int8), ("value", np.float32)):
            arrays[key] = arrays[key].astype(dt)
        np.savez_compressed(out / f"seed_{71_000_000 + 10 * k + 1}.npz", source_seed=seed, repeat=a.repeat, **arrays)
    print(json.dumps({"events": len(events), "held_out": held, "games_missing": missing, **count,
                      "games": len(by_game), "unique_samples": unique, "repeat": a.repeat,
                      "trap_samples": unique * a.repeat}))


if __name__ == "__main__":
    main()
