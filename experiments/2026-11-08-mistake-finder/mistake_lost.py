"""Second look at the trap events the loop finder called lost: the rider's continuation after the teacher's
TEACH moves now SEARCHES (net, CONT iterations) instead of playing the net's top move; only events listed as
lost_early in --lost files are examined (SAMPLE of them per run, seeded). Otherwise as below.

Where was OUR NET's mistake? mistake.py on the loop's self-play games (every rider is our net), looking back up
to BACK turns: the teachers play the first TEACH moves of each escape test, then the rider and the 2 nearest
opponents continue with the net's top legal move (no search), so 256-turn tests stay affordable.

    python mistake.py OUT.jsonl RUN_FILES... --net NET.npz --workers 18

Escape test from turn t: the rider moves by a strong teacher, two of them tried in turn: plain MCTS (no net, TEACHER
iterations, one tree; SEEDS runs) and the paranoid minimax (agents/mm_paranoid, MINIMAX_S per move, deterministic),
its 2 nearest opponents by the net (400 iterations), the rest repeat their recorded moves, until AFTER turns past
the original seal; escaped = alive in a region of >= OPEN cells. A turn is escapable if any of SEEDS runs escapes.
Back-off 2, 4, 8, ... BACK turns before the seal finds an escapable turn; bisection between it and the first
non-escapable turn after it gives t*, the last escapable one. The escaping teacher's first move there is the label;
each test records which teacher escaped, so the two can be compared. Every test run stores its full line (every
rider's move each turn from t, as F/L/R/- per rider), escaped or not: each move of an escaping line is a labelled
position, and the lines replay as animations.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from proof import DIRS, NAMES, SMALL, states  # noqa: E402

TEACHER = 6400
OPPONENT = 400
OPEN = 500
AFTER = 20
SEEDS = 2
MINIMAX_S = 0.75
BACK = 256
TEACH = 20
CONT = 800
SAMPLE = 60
LOST = set()


def run(rec, snaps, t, me, team, until, seed, teacher="mcts", first=None):
    """(escaped, the rider's first move, the line: one F/L/R/- string per turn) playing from turn t to `until`."""
    import agents.mm_paranoid.search as S
    from agents.mcts import play as P
    from tron.optimized.fill import nb_isolated, nb_region
    from tron.optimized.rules import nb_step
    board, heads, heading, alive = (a.copy() for a in snaps[t])
    death = np.full(len(alive), -1, np.int32)
    turn, chosen, line = t, None, []
    for k in range(until - t):
        if not alive[me] or alive.sum() < 2 or t + k >= len(rec["moves"]):
            break
        codes = rec["moves"][t + k]
        moves = np.array(["FLR".index(c) if c in "FLR" else 0 for c in codes], np.int32)
        for i in [me, *team]:
            if not alive[i]:
                continue
            if i == me and k == 0 and first is not None:
                moves[i] = first
                continue
            if i != me:
                moves[i] = _net_move(board, heads, heading, alive, i)
                continue
            if k >= TEACH:
                os.environ.update(MCTS_NET=os.environ["NET"], MCTS_OPPONENTS="7", MCTS_ITERATIONS=str(CONT))
                others = [j for j in np.flatnonzero(alive) if j != i]
                P._seed = lambda h, b, s=seed, k=k, i=i: 7_919 * (s + 1) + 31 * k + i
                P._reuse["tree"] = None
                moves[i] = NAMES.index(P.play(board.copy(), (int(heads[i, 0]), int(heads[i, 1]), DIRS[heading[i]]),
                                              [(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others]))
                continue
            if i == me and teacher == "minimax":
                S.TIME_LIMIT = MINIMAX_S
                moves[i] = int(S.policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), i, 0.0))
                continue
            own = i == me
            os.environ.update(MCTS_NET="" if own else os.environ["NET"], MCTS_OPPONENTS="0" if own else "7",
                              MCTS_ITERATIONS=str(TEACHER if own else OPPONENT))
            others = [j for j in np.flatnonzero(alive) if j != i]
            P._seed = lambda h, b, s=seed, k=k, i=i: 7_919 * (s + 1) + 31 * k + i
            P._reuse["tree"] = None
            moves[i] = NAMES.index(P.play(board.copy(), (int(heads[i, 0]), int(heads[i, 1]), DIRS[heading[i]]),
                                          [(int(heads[j, 0]), int(heads[j, 1]), DIRS[heading[j]]) for j in others]))
        if k == 0:
            chosen = int(moves[me])
        line.append("".join("FLR"[m] if alive[j] else "-" for j, m in enumerate(moves)))
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    if not alive[me]:
        return False, chosen, line
    r, c = int(heads[me, 0]), int(heads[me, 1])
    return bool((not nb_isolated(board, heads, alive, me)) and nb_region(board, r, c).sum() >= OPEN), chosen, line


_NET = {}


def _net_move(board, heads, heading, alive, i):
    """The net's most probable move among those that do not enter a trail (forward if none is free)."""
    from agents.mcts.standard import load_net, net_forward, net_input
    from tron.encoding import DC, DR, TURN
    if "w" not in _NET:
        _NET["crop"], _NET["w"] = load_net(os.environ["NET"])
    p, _ = net_forward(_NET["w"], net_input(board, heads, heading, alive, i, _NET["crop"]))
    n = board.shape[0]
    free = [m for m in range(3) if not board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                              (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n]]
    return max(free, key=lambda m: p[m]) if free else 0


def escapable(rec, snaps, t, me, team, until, found):
    """Any teacher escapes from t: (True, its first move), recording each teacher's result in found[t]."""
    found[t] = {"runs": []}
    answer = (False, None)
    for teacher, seeds in (("mcts", SEEDS), ("minimax", 1)):
        ok = False
        for s in range(seeds):
            ok, move, line = run(rec, snaps, t, me, team, until, s, teacher)
            found[t]["runs"].append({"teacher": teacher, "seed": s, "escaped": ok, "first": move, "moves": line,
                                     "movers": {"rider": f"{teacher}" + (f" {TEACHER}" if teacher == "mcts" else f" {MINIMAX_S}s")
                                                + f" for {TEACH} moves, then net search {CONT}",
                                                "team": "the net's top move", "rest": "recorded"}})
            if ok:
                break
        found[t][teacher] = ok
        if ok and not answer[0]:
            answer = (True, move, teacher)
    return answer if answer[0] else (False, None, None)


def one(args):
    rec, net = args
    os.environ.update(MCTS_THREADS="1", MCTS_PUCT="1.0", NET=net)
    import agents.mm_paranoid.search as S
    snaps, sealed = states(rec)
    rows = []
    for me, (s, cells) in sealed.items():
        if cells >= SMALL or (rec["seed"], me) not in LOST:
            continue
        board, heads, heading, alive = snaps[max(0, s - BACK)]
        team = [int(j) for j in S.nearest_opponents(snaps[s][1], snaps[s][3], me, board.shape[0], 2)]
        until = min(s + AFTER, len(rec["moves"]))
        tested, good, bad = {}, None, s
        back = 2
        while back <= BACK and s - back >= 1:
            t = s - back
            ok, move, who = escapable(rec, snaps, t, me, team, until, tested)
            if ok:
                good = (t, move, who)
                break
            bad, back = t, back * 2
        if good is None:
            rows.append(dict(seed=rec["seed"], agent=rec["players"][me], rider=me, seal=s, region=cells, lost_early=True,
                             tested=tested))
            continue
        lo, hi, label, who = good[0], bad, good[1], good[2]          # lo escapable, hi not
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, move, by = escapable(rec, snaps, mid, me, team, until, tested)
            if ok:
                lo, label, who = mid, move, by
            else:
                hi = mid
        played = "FLR".index(rec["moves"][lo][me]) if rec["moves"][lo][me] in "FLR" else 0
        rows.append(dict(seed=rec["seed"], agent=rec["players"][me], rider=me, seal=s, region=cells, lost_early=False,
                         mistake_turn=lo, before_seal=s - lo, played=played, label=label, teacher=who, tested=tested))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--net", required=True)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--lost", nargs="+", required=True, help="finder results: their lost_early events are re-tested")
    a = ap.parse_args()
    recs = []
    for f in sorted(a.files):
        with np.load(f) as d:
            mv = ["".join("FLR"[int(m)] for m in row) for row in d["moves"]]
        recs.append({"players": ["loop net"] * 17, "size": 128, "max_turns": 2000,
                     "seed": int(Path(f).stem.split("_")[1]), "moves": mv})
    lost = [(r["seed"], r["rider"]) for f in a.lost for r in map(json.loads, open(f)) if r["lost_early"]]
    pick = np.random.default_rng(0).permutation(len(lost))[:SAMPLE]
    LOST.update(lost[i] for i in pick)
    recs = [r for r in recs if any(r["seed"] == s for s, _ in LOST)]
    print(f"{len(LOST)} lost events re-tested, in {len(recs)} games", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for k, rows in enumerate(ex.map(one, [(r, a.net) for r in recs])):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{k + 1}/{len(recs)} game: {len(rows)} trap events", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
