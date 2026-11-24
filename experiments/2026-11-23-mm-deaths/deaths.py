"""How every rider ended, in the minimax tournaments of 17-18 Nov, replayed from the stored moves.

    python deaths.py results/riders.jsonl [--workers 8]

Games: experiments/2026-11-17-mm-all-versions (200, 8 minimax) and 2026-11-17-mm-opponent-table (127, 5 minimax,
2 MCTS, greedy_space). Both were played with stop_sealed: once a rider is sealed off (nobody else can ever enter its
region) the shared solver (tron.optimized.fill) moves it, and each seat stores the turn `sealed`.

One row per rider and game:
- end: "sealed" (sealed off, then filled by the solver), "head-on" (died entering a cell another rider entered on the
  same turn, or a head), "crash" (died entering a trail with no other rider involved), "alive" (open at turn 2000).
- for "sealed": the region at the seal, the solver's bound on what can be filled there (nb_usable), the cells filled
  before dying or reaching turn 2000, and who sealed it:
  "own" (only our move closes the last opening; selfseal_scan's test, 2026-11-08-mistake-finder),
  "team" / "outsider" (the riders whose heads touched our region the turn before: a head next to the region keeps
  it open, so the seal comes when that rider moves on or dies and its trail closes the opening),
  "other" (no head touched the region the turn before).
  Team = the 2 nearest living opponents at the turn before (agents.mm_paranoid.search.nearest_opponents), the riders
  every minimax searches against.
- for an own seal, the other legal moves at the turn before, everyone else unmoved: the region each enters, and
  whether that one is sealed too (as selfseal_scan).
- for "head-on" / "crash": who else entered the cell, team or outsider, and how many free moves we had.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GAMES = [ROOT / "experiments/2026-11-17-mm-all-versions/results/128",
         ROOT / "experiments/2026-11-17-mm-opponent-table/results/128"]
N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)                  # north, east, south, west (tron.encoding)


def name(seat):
    return seat.split(".")[1]


def touches(region, heads, alive, me):
    n = region.shape[0]
    return [j for j in range(len(alive)) if j != me and alive[j]
            and any(region[(int(heads[j, 0]) + dr) % n, (int(heads[j, 1]) + dc) % n] for dr, dc in N4)]


def ahead(heads, heading, i, m, n):
    h = (int(heading[i]) + (0, -1, 1)[m]) % 4
    return (int(heads[i, 0]) + DR[h]) % n, (int(heads[i, 1]) + DC[h]) % n


def scan(path):
    from agents.mm_paranoid.search import nearest_opponents
    from experiments.gameview import moves_from_record
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.fill import nb_region, nb_usable
    from tron.optimized.rules import nb_step

    d = json.loads(Path(path).read_text())
    seats, n, seed = d["lineup"], d["size"], d["seeds"][0]
    result, moves = d["results"][0], moves_from_record({"moves": d["moves"][0]})
    riders = len(seats)
    board, heads, heading, alive, death = from_game(TronGame(n_riders=riders, size=n, seed=seed))
    snaps = [(board.copy(), heads.copy(), heading.copy(), alive.copy())]
    for t in range(len(moves)):
        nb_step(board, heads, heading, alive, death, t, moves[t].astype(np.int32))
        snaps.append((board.copy(), heads.copy(), heading.copy(), alive.copy()))
    last = len(snaps) - 1
    rows = []
    for i in range(riders):
        r = result[i]
        row = {"game": Path(path).parent.parent.parent.name, "seed": seed, "rider": i, "agent": name(seats[i]),
               "rank": r["rank"], "survived": r["survived"], "sealed": r["sealed"]}
        s = r["sealed"]
        dead_at = next((t for t in range(1, last + 1) if snaps[t - 1][3][i] and not snaps[t][3][i]), None)
        if s is not None:
            b1, h1, hd1, a1 = snaps[s]
            b0, h0, hd0, a0 = snaps[s - 1]
            region = nb_region(b1, int(h1[i, 0]), int(h1[i, 1]))
            team = nearest_opponents(h0, a0, i, n, 2)
            row.update(end="sealed", region=int(region.sum()), bound=int(nb_usable(b1, int(h1[i, 0]), int(h1[i, 1]))),
                       filled=(dead_at - s - 1 if dead_at is not None else last - s), died=dead_at is not None,
                       alive_at_seal=int(a1.sum()))
            before = nb_region(b0, int(h0[i, 0]), int(h0[i, 1]))
            near = touches(before, h0, a0, i)
            mine = b0.copy()
            mine[int(h1[i, 0]), int(h1[i, 1])] = 1
            own = bool(near) and not touches(nb_region(mine, int(h1[i, 0]), int(h1[i, 1])), h0, a0, i)
            by, alts = "other", []
            if own:
                by = "own"
                for m in range(3):
                    if m == moves[s - 1][i]:
                        continue
                    rr, cc = ahead(h0, hd0, i, m, n)
                    if b0[rr, cc]:
                        continue
                    b2 = b0.copy()
                    b2[rr, cc] = 1
                    reg = nb_region(b2, rr, cc)
                    alts.append({"region": int(reg.sum()), "sealed": not touches(reg, h0, a0, i)})
            elif near:
                # A head next to our region keeps it open, so a rider never seals us with the cell it enters: the
                # seal comes the turn it moves on (or dies) and its trail closes the opening. The sealers are the
                # riders whose heads still touched our region the turn before.
                by = "team" if any(j in team for j in near) else "outsider"
                row["sealer"] = name(seats[near[0]])
                row["sealer_died"] = bool(not a1[near[0]])
            row.update(by=by, alts=alts)
        elif dead_at is None:
            row["end"] = "alive"
        else:
            b0, h0, hd0, a0 = snaps[dead_at - 1]
            b1, h1, _, _ = snaps[dead_at]
            team = nearest_opponents(h0, a0, i, n, 2)
            target = ahead(h0, hd0, i, int(moves[dead_at - 1][i]), n)
            free = [m for m in range(3) if not b0[ahead(h0, hd0, i, m, n)]]
            others = [j for j in range(riders) if j != i and a0[j] and tuple(int(x) for x in h1[j]) == target]
            if not b0[target] and others:
                j = others[0]
                row.update(end="head-on", by="team" if j in team else "outsider", other=name(seats[j]))
            else:
                row.update(end="crash", head=bool(any(tuple(int(x) for x in h0[j]) == target for j in range(riders))))
            row["free_moves"] = len(free)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(str(p) for g in GAMES for p in g.glob("seed_*.json"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(scan, files):
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"{len(files)} games scanned", file=sys.stderr)


if __name__ == "__main__":
    main()
