"""How often the hard check would fire on the moves our MCTS seats really played, and what followed.

    python fire_rate.py [--ratios 0.5 0.7] [--sources leaf-value/run1 leaf-value/run2 gen3-recipe/run4]

Every turn of every MCTS seat (not greedy) that is not sealed off and has a free alternative: the cells reachable
after each move; the check fires when the played move keeps < RATIO of the best. For the fired moves: was the rider
sealed off within 30 turns, and its final place, against the same seats' moves where it did not fire.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from tron import archive  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402
from veto import reach  # noqa: E402

SOON = 30


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.7])
    ap.add_argument("--sources", nargs="+", default=["leaf-value/run1", "leaf-value/run2", "gen3-recipe/run4"])
    a = ap.parse_args()
    moves_seen, fired, rows = 0, {r: [] for r in a.ratios}, 0
    for source in a.sources:
        for row in archive.query(source=source):
            g = archive.load(row["id"])
            seats = row.get("seats") or []
            ours = [i for i, s in enumerate(seats) if "greedy" not in s]
            n = g["size"]
            board = np.zeros((n, n), np.uint8)
            heads = np.ascontiguousarray(g["starts"][:, :2], np.int32)
            heading = np.ascontiguousarray(g["starts"][:, 2], np.int8)
            board[heads[:, 0], heads[:, 1]] = 1
            alive = np.ones(len(heads), np.bool_)
            death = np.full(len(heads), -1, np.int32)
            mv = np.asarray(g["moves"], np.int32)
            sealed_at = {}
            events = []
            for t in range(len(mv)):
                if alive.sum() <= 1:
                    break
                for i in ours:
                    if not alive[i] or i in sealed_at:
                        continue
                    if nb_isolated(board, heads, alive, i):
                        sealed_at[i] = t
                        continue
                    cells = reach(board, heads, heading, i)
                    if sum(c > 0 for c in cells) < 2:
                        continue
                    moves_seen += 1
                    for r in a.ratios:
                        if cells[mv[t, i]] < r * max(cells):
                            events.append((r, t, i, cells, int(mv[t, i])))
                nb_step(board, heads, heading, alive, death, t, mv[t])
            for r, t, i, cells, played in events:
                seal = sealed_at.get(i)
                fired[r].append({"soon": seal is not None and seal - t <= SOON, "rank": row["ranks"][i]})
            rows += 1
    print(f"{rows} games, {moves_seen} contested moves by MCTS seats")
    for r in a.ratios:
        f = fired[r]
        print(f"ratio {r}: fires on {len(f)} moves ({1000 * len(f) / max(1, moves_seen):.2f} per 1000); "
              f"sealed off within {SOON} turns after: {sum(x['soon'] for x in f)}; "
              f"final place of those riders: mean {np.mean([x['rank'] for x in f]) if f else float('nan'):.2f}")


if __name__ == "__main__":
    main()
