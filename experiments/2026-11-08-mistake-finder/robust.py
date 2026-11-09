"""Are the mistake finder's labels true escapes, or escapes from careless opponents?

    python robust.py OUT.jsonl --labels FILE... --games DIR... --net NET.npz --workers 9

For every real label (an escapable trap where the move played differs from the escaping one): replay from the
decisive turn with our rider playing the label, then continuing exactly as in the finder (its teacher for TEACH
moves, then the net's top move), while its 2 nearest opponents now SEARCH (MCTS with the net, STRONG iterations)
for the whole test instead of playing the net's top move; the other riders repeat their recorded moves. SEEDS
replays; robust = escapes in all, fragile = in some, exploit = in none. Every replay's full line is stored.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mistake_loop as ML  # noqa: E402
from proof import DIRS, NAMES, states  # noqa: E402

STRONG = 3200
SEEDS = 3


def replay(rec, snaps, t, me, team, until, seed, teacher, label):
    import agents.mm_paranoid.search as S
    from agents.mcts import play as P
    from tron.optimized.fill import nb_isolated, nb_region
    from tron.optimized.rules import nb_step
    board, heads, heading, alive = (a.copy() for a in snaps[t])
    death = np.full(len(alive), -1, np.int32)
    turn, line = t, []
    for k in range(until - t):
        if not alive[me] or alive.sum() < 2 or t + k >= len(rec["moves"]):
            break
        codes = rec["moves"][t + k]
        moves = np.array(["FLR".index(c) if c in "FLR" else 0 for c in codes], np.int32)
        for i in [me, *team]:
            if not alive[i]:
                continue
            others = [j for j in np.flatnonzero(alive) if j != i]
            obs = (board.copy(), (int(heads[i, 0]), int(heads[i, 1]), DIRS[heading[i]]),
                   [(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others])
            P._seed = lambda h, b, s=seed, k=k, i=i: 7_919 * (s + 1) + 31 * k + i
            P._reuse["tree"] = None
            if i == me:
                if k == 0:
                    moves[i] = label
                elif k >= ML.TEACH:
                    moves[i] = ML._net_move(board, heads, heading, alive, i)
                elif teacher == "minimax":
                    S.TIME_LIMIT = ML.MINIMAX_S
                    moves[i] = int(S.policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), i, 0.0))
                else:
                    os.environ.update(MCTS_NET="", MCTS_OPPONENTS="0", MCTS_ITERATIONS=str(ML.TEACHER))
                    moves[i] = NAMES.index(P.play(*obs))
            else:                                   # a strong opponent: searches with the net
                os.environ.update(MCTS_NET=os.environ["NET"], MCTS_OPPONENTS="7", MCTS_ITERATIONS=str(STRONG))
                moves[i] = NAMES.index(P.play(*obs))
        line.append("".join("FLR"[m] if alive[j] else "-" for j, m in enumerate(moves)))
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    if not alive[me]:
        return False, line
    r, c = int(heads[me, 0]), int(heads[me, 1])
    return bool((not nb_isolated(board, heads, alive, me)) and nb_region(board, r, c).sum() >= ML.OPEN), line


def one(args):
    lab, path, net = args
    os.environ.update(MCTS_THREADS="1", MCTS_PUCT="1.0", NET=net)
    import agents.mm_paranoid.search as S
    with np.load(path) as d:
        mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
    rec = {"players": ["loop net"] * 17, "size": 128, "max_turns": 2000, "seed": lab["seed"], "moves": mv}
    snaps, _ = states(rec)
    s, me, t = lab["seal"], lab["rider"], lab["mistake_turn"]
    team = [int(j) for j in S.nearest_opponents(snaps[s][1], snaps[s][3], me, 128, 2)]
    until = min(s + ML.AFTER, len(mv))
    runs = []
    for seed in range(SEEDS):
        ok, line = replay(rec, snaps, t, me, team, until, seed, lab["teacher"], lab["label"])
        runs.append({"seed": seed, "escaped": ok, "moves": line})
    n = sum(r["escaped"] for r in runs)
    tag = "robust" if n == SEEDS else "fragile" if n else "exploit"
    return {**{k: v for k, v in lab.items() if k != "tested"}, "strong": STRONG, "escapes": n, "tag": tag,
            "movers": {"rider": f"label, then {lab['teacher']} for {ML.TEACH} moves, then the net's top move",
                       "team": f"mcts net {STRONG}", "rest": "recorded"}, "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = {int(p.stem.split("_")[1]): p for d in a.games for p in Path(d).glob("seed_*.npz")}
    labels = [r for f in a.labels for r in map(json.loads, open(f))
              if not r["lost_early"] and r["label"] != r["played"] and r["seed"] in files]
    labels = labels[:a.limit] if a.limit else labels
    print(f"{len(labels)} labels", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for k, r in enumerate(ex.map(one, [(lab, str(files[lab["seed"]]), a.net) for lab in labels])):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k + 1}/{len(labels)} seed {r['seed']} rider {r['rider']}: {r['tag']} ({r['escapes']}/{SEEDS})",
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
