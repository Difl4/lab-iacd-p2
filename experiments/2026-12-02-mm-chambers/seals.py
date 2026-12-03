"""Every own seal of the 12 games that had an open move too: what the agent's evaluation says of sealing and of staying
open (everyone else playing what they played), and which of the two its search picks at 1 and 2 rounds.

    python experiments/2026-12-02-mm-chambers/seals.py

Moves are sealing or open by deaths.py's test (our move alone closes the last opening). "fair" is the free cells over
the living riders. Deeper columns only use positions where every depth finished (no clock).
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from why import FILES, ROOT, ends


def seals(path):
    from agents.mm_brs_chambers import search as chambers
    from agents.mm_brs_fast import search as fast
    from experiments.gameview import moves_from_record
    from tests.test_mm_brs_fast import state_of
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.chambers import nb_chamber_values
    from tron.optimized.features import nb_territory
    from tron.optimized.fill import nb_isolated, nb_usable
    from tron.optimized.rules import nb_step
    g = json.loads(open(path).read())
    moves = moves_from_record({"moves": g["moves"]})
    own = {(r["sealed"], r["rider"]) for r in ends(path) if r["end"] == "sealed" and r["by"] == "own"}
    board, heads, heading, alive, death = from_game(TronGame(n_riders=8, size=128, seed=g["seed"]))
    rows = []
    for t in range(len(moves)):
        for s, i in own:
            if s != t + 1:
                continue
            value, kind = {}, {}
            evaluate = nb_chamber_values if g["names"][i] == "mm_brs_chambers" else nb_territory
            module = chambers if g["names"][i] == "mm_brs_chambers" else fast
            opts = []
            for m in range(3):
                # sealing or open: our move alone
                b, h, hd, a, d = board.copy(), heads.copy(), heading.copy(), alive.copy(), death.copy()
                joint = moves[t].astype(np.int32).copy()
                joint[i] = m
                nb_step(b, h, hd, a, d, t, joint)
                if not a[i]:
                    continue
                alone, at = board.copy(), heads.copy()
                at[i] = h[i]
                alone[h[i, 0], h[i, 1]] = 1
                kind[m] = "seal" if nb_isolated(alone, at, alive, i) else "open"
                others = [j for j in range(8) if a[j] and j != i]
                v = evaluate(b, h, a)
                value[m] = int(v[i]) - int(sum(v[j] for j in others))
                opts.append({"move": m, "kind": kind[m], "value": value[m], "mine": int(v[i]),
                             "others": int(sum(v[j] for j in others)), "territory": int(nb_territory(b, h, a)[i]),
                             "room": int(nb_usable(b, int(h[i, 0]), int(h[i, 1])))})
            played = int(moves[t][i])
            if kind.get(played) != "seal" or "open" not in kind.values():
                continue
            state = state_of(board, heads, heading, alive, i)
            module.base.deadline = np.inf
            module.clear()
            picks = [kind.get(module.search(state, d)[0], "dead") for d in (1, 2)]
            rows.append({"agent": g["names"][i], "seed": g["seed"], "turn": t, "options": opts, "picks": picks,
                         "fair": int((board == 0).sum()) / int(alive.sum()), "alive": int(alive.sum()),
                         "played": played, "rank": g["seats"][i]["rank"]})
        nb_step(board, heads, heading, alive, death, t, moves[t].astype(np.int32))
    return rows


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = [r for rs in pool.map(seals, FILES) for r in rs]
    out = open(FILES[0].parent / "seals.jsonl", "w")
    for r in rows:
        out.write(json.dumps(r) + "\n")
    for agent in ("mm_brs_chambers", "mm_brs_fast"):
        mine = [r for r in rows if r["agent"] == agent]
        gap, room, share, others = [], [], [], []
        for r in mine:
            seal = next(o for o in r["options"] if o["move"] == r["played"])
            best = max((o for o in r["options"] if o["kind"] == "open"), key=lambda o: o["value"])
            gap.append(seal["value"] - best["value"])
            room.append(seal["room"])
            share.append(best["mine"])
            others.append(seal["others"] - best["others"])
        gap, room, share, fair = map(np.array, (gap, room, share, [r["fair"] for r in mine]))
        print(f"\n{agent}: {len(mine)} own seals with an open move")
        print(f"  evaluation higher for: sealing {(gap > 0).sum()}, open {(gap < 0).sum()}, equal {(gap == 0).sum()}; "
              f"gap median {np.median(gap):+.0f}")
        print(f"  the search at 1 / 2 rounds seals: {sum(r['picks'][0] == 'seal' for r in mine)} / "
              f"{sum(r['picks'][1] == 'seal' for r in mine)}")
        print(f"  by evaluation side, seals at 1 / 2 rounds: "
              + "; ".join(f"{side} {sum(mine[k]['picks'][0] == 'seal' for k in idx)}/{sum(mine[k]['picks'][1] == 'seal' for k in idx)} of {len(idx)}"
                          for side, idx in (("sealing higher", np.flatnonzero(gap > 0)), ("open higher", np.flatnonzero(gap < 0)))))
        print(f"  room sealed (median) {np.median(room):.0f}, our share if open {np.median(share):.0f}, "
              f"share > room in {(share > room).sum()}; opponents gain by our sealing {np.median(others):+.0f}")
        print(f"  room / fair share: median {np.median(room / fair):.2f}; below 1: {(room < fair).sum()}, "
              f"below 0.75: {(room < .75 * fair).sum()}, below 0.5: {(room < .5 * fair).sum()}")


if __name__ == "__main__":
    main()
