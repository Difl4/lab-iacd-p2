"""Why the chambers lost: how each rider ended (deaths.py of 2026-11-23-mm-deaths, on these games) and, on positions
of the same games, how deep each search goes in 0.25 s and how often the two choose differently at the same depth.

    python experiments/2026-12-02-mm-chambers/why.py
"""

import json
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
FILES = sorted((HERE / "results").glob("seed_*.json"))


def ends(path):
    spec = util.spec_from_file_location("deaths", ROOT / "experiments/2026-11-23-mm-deaths/deaths.py")
    deaths = util.module_from_spec(spec)
    spec.loader.exec_module(deaths)
    g = json.loads(Path(path).read_text())
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump({"lineup": [f"agents.{a}.play:play" for a in g["names"]], "size": 128, "seeds": [g["seed"]],
                   "results": [g["seats"]], "moves": [g["moves"]]}, f)
        f.flush()
        return deaths.scan(f.name)


def choices(path):
    """Every 25 turns, from the seat of each rider in turn: the depth done in 0.25 s and the moves at depths 1, 2."""
    from agents.mm_brs_chambers import search as chambers
    from agents.mm_brs_fast import search as fast
    from experiments.gameview import moves_from_record
    from tests.test_mm_brs_fast import state_of
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.fill import nb_isolated
    from tron.optimized.rules import nb_step
    g = json.loads(Path(path).read_text())
    board, heads, heading, alive, death = from_game(TronGame(n_riders=8, size=128, seed=g["seed"]))
    rows = []
    for t, move in enumerate(moves_from_record({"moves": g["moves"]})):
        if t and t % 25 == 0 and alive.sum() > 1:
            i = (t // 25) % 8
            if alive[i] and not nb_isolated(board, heads, alive, i):
                state = state_of(board, heads, heading, alive, i)
                row = {"turn": t}
                for name, module in (("chambers", chambers), ("fast", fast)):
                    module.clear()
                    module.base.deadline = time.perf_counter() + 0.25
                    done = 0
                    try:
                        for depth in range(1, 41):
                            module.search(state, depth)
                            done = depth
                    except module.base.OutOfTime:
                        pass
                    module.clear()
                    module.base.deadline = np.inf
                    row[name] = (done, [module.search(state, d)[0] for d in (1, 2)])
                rows.append(row)
        nb_step(board, heads, heading, alive, death, t, move.astype(np.int32))
    return rows


def main():
    with ProcessPoolExecutor(6) as pool:
        riders = [r for rows in pool.map(ends, FILES) for r in rows]
        picks = [r for rows in pool.map(choices, FILES) for r in rows]
    for agent in ("mm_brs_chambers", "mm_brs_fast"):
        mine = [r for r in riders if r["agent"] == agent]
        sealed = [r for r in mine if r["end"] == "sealed"]
        own = [r for r in sealed if r["by"] == "own"]
        ways = defaultdict(int)
        for r in mine:
            ways[r["end"] if r["end"] != "sealed" else f"sealed by {r['by']}"] += 1
        opened = [a for r in own for a in r["alts"] if not a["sealed"]]
        print(f"\n{agent}: {len(mine)} riders, {dict(ways)}")
        print(f"  seal: turn {np.median([r['sealed'] for r in sealed]):.0f}, region (median) "
              f"{np.median([r['region'] for r in sealed]):.0f}, (mean) {np.mean([r['region'] for r in sealed]):.0f}, "
              f"under 500 cells {np.mean([r['region'] < 500 for r in sealed]):.0%}")
        print(f"  own seals: turn {np.median([r['sealed'] for r in own]):.0f}, region "
              f"{np.median([r['region'] for r in own]):.0f}, an open move existed "
              f"{np.mean([any(not a['sealed'] for a in r['alts']) for r in own]):.0%}, its region "
              f"{np.median([a['region'] for a in opened]):.0f}")
    for lo, hi in ((0, 150), (150, 300), (300, 2000)):
        p = [r for r in picks if lo <= r["turn"] < hi]
        print(f"\nturns {lo}-{hi}: {len(p)} positions, depth in 0.25 s: chambers "
              f"{np.mean([r['chambers'][0] for r in p]):.2f}, fast {np.mean([r['fast'][0] for r in p]):.2f}; "
              f"another move at depth 1 {np.mean([r['chambers'][1][0] != r['fast'][1][0] for r in p]):.0%}, "
              f"at depth 2 {np.mean([r['chambers'][1][1] != r['fast'][1][1] for r in p]):.0%}")


if __name__ == "__main__":
    main()
