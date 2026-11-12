"""A safety check on the move the search chose, at the root: does it keep us out of self-sealing? Offline, three tests.

    python veto.py [--ratio 0.5]

The rule: for each of our three moves, the cells we could still reach after it (our new cell added, nothing else
moved). If the chosen move keeps less than RATIO of the best alternative's, play the move that keeps the most.

1. Our tournament self-seals (days 1 and 2): the position before the move that sealed us; would the rule change it?
2. The mistake finder's confirmed escapes (robust labels, gens 1-2): the decisive position, the move played and the
   strong player's escape; does the rule leave the played move, and does it pick the escape?
3. False alarms: the window-size experiment's 150 positions with the tournament agent's move; how often does the rule
   override it?
"""

import argparse
import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE.parent / "2026-11-10-tournament-day2"), str(HERE.parent / "2026-11-10-window-size")]
from tron import archive  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.fill import nb_isolated, nb_region  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

US = "the-gummy-bears"
MOVES = ("forward", "left", "right")


def reach(board, heads, heading, me):
    """Per move (forward, left, right): the cells reachable from our head after it, -1 if it crashes."""
    n = board.shape[0]
    out = []
    for m in range(3):
        h = (heading[me] + TURN[m]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            out.append(-1)
            continue
        board[r, c] = 1
        out.append(int(nb_region(board, r, c).sum()))
        board[r, c] = 0
    return out


def veto(cells, chosen, ratio):
    """The move to play: the chosen one, unless it keeps < ratio of the best alternative's cells."""
    best = int(np.argmax(cells))
    return best if cells[chosen] < ratio * cells[best] else chosen


def replay(starts, moves, size, stop):
    """Board, heads, heading, alive after `stop` turns."""
    board = np.zeros((size, size), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    turn = 0
    while turn < stop and alive.sum() > 1:
        turn = nb_step(board, heads, heading, alive, death, turn, np.asarray(moves[turn], np.int32))
    return board, heads, heading, alive


def tournament_seals(ratio):
    import report as day2                                         # the transcript parser and seal finder
    rows = []
    for zpath, day in ((REPO / "experiments/2026-11-09-tournament-day1/proj2-transcripts-2026-11-09.zip", "2026-11-09/"),
                       (REPO / "experiments/2026-11-10-tournament-day2/proj2-transcripts-2026-11-10.zip", "2026-11-10/")):
        with zipfile.ZipFile(zpath) as z:
            for name in sorted(n for n in z.namelist() if n.startswith(day) and n.endswith(".txt")):
                g = day2.parse(z.read(name).decode())
                me, t = g["teams"].index(US), None
                starts = np.array([[g["rows"][x]["row"], g["rows"][x]["col"], g["rows"][x]["heading"]] for x in g["teams"]])
                moves = [[{"F": 0, "L": 1, "R": 2}.get(ch, 0) for ch in line] for line in g["moves"]]
                board, heads, heading, alive = replay(starts, moves, g["size"], 0)
                death = np.full(len(heads), -1, np.int32)
                for k in range(len(moves)):              # one pass: keep the position before each turn
                    before = (board.copy(), heads.copy(), heading.copy())
                    nb_step(board, heads, heading, alive, death, k, np.asarray(moves[k], np.int32))
                    if not alive[me]:
                        break
                    if nb_isolated(board, heads, alive, me):
                        t = k + 1
                        break
                if t is None:
                    continue
                cells = reach(*before, me)
                played = moves[t - 1][me]
                rows.append({"day": day[:-1], "game": g["game"], "turn": t, "cells": cells, "played": MOVES[played],
                             "veto": MOVES[veto(cells, played, ratio)]})
    return rows


def escapes(ratio):
    rows = []
    for f in ("robust_gen1.jsonl.gz", "robust_gen2.jsonl.gz"):
        for e in map(json.loads, gzip.open(HERE.parent / "2026-11-08-mistake-finder" / "results" / f, "rt")):
            if e.get("tag") != "robust":
                continue
            source = "loop/gen_001" if e["seed"] < 2_000_000 else "loop/gen_002"
            row = next(r for r in archive.query(source=source) if r["seed"] == e["seed"])
            g = archive.load(row["id"])
            board, heads, heading, alive = replay(g["starts"], g["moves"], g["size"], e["mistake_turn"])
            assert int(g["moves"][e["mistake_turn"], e["rider"]]) == e["played"], (e["seed"], e["rider"])
            cells = reach(board, heads, heading, e["rider"])
            choice = veto(cells, e["played"], ratio)
            rows.append({"seed": e["seed"], "turn": e["mistake_turn"], "cells": cells, "played": MOVES[e["played"]],
                         "escape": MOVES[e["label"]], "veto": MOVES[choice], "seal_in": e["seal"] - e["mistake_turn"]})
    return rows


def false_alarms(ratio):
    from reference import positions
    ref = {(r["game"], r["turn"], r["rider"]): r for r in
           map(json.loads, open(HERE.parent / "2026-11-10-window-size" / "results" / "reference.jsonl"))}
    rows = []
    for gid, seed, turn, me, board, heads, heading, alive in positions("leaf-value/run1", 150):
        r = ref.get((gid, turn, me))
        if r is None:
            continue
        chosen = MOVES.index(max(set(r["moves"]), key=r["moves"].count))
        cells = reach(board, heads, heading, me)
        rows.append({"turn": turn, "cells": cells, "ref": MOVES[chosen], "veto": MOVES[veto(cells, chosen, ratio)]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ratio", type=float, default=0.5)
    a = ap.parse_args()
    out = {"ratio": a.ratio, "tournament": tournament_seals(a.ratio), "escapes": escapes(a.ratio),
           "reference": false_alarms(a.ratio)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"veto_{a.ratio}.json").write_text(json.dumps(out, indent=1))
    t, e, r = out["tournament"], out["escapes"], out["reference"]
    print(f"1. tournament self-seals: {len(t)}; the rule changes the move in {sum(x['veto'] != x['played'] for x in t)}")
    for x in t:
        print(f"   {x['day']} game {x['game']:02d} turn {x['turn']}: cells after F/L/R {x['cells']}, played {x['played']}, rule {x['veto']}")
    changed = [x for x in e if x["veto"] != x["played"]]
    print(f"2. confirmed escapes: {len(e)}; the rule changes the played move in {len(changed)}, "
          f"to the escape in {sum(x['veto'] == x['escape'] for x in changed)} "
          f"(decisive turn {np.median([x['seal_in'] for x in e]):.0f} turns before the seal, median)")
    print(f"3. tournament-agent moves on 150 positions: the rule overrides {sum(x['veto'] != x['ref'] for x in r)} of {len(r)}")


if __name__ == "__main__":
    main()
