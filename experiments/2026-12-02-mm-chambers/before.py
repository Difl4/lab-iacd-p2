"""How our share (territory / fair share) changed in the turns before each own seal of seals.py (results/seals.jsonl).

    python experiments/2026-12-02-mm-chambers/before.py
"""

import json

import numpy as np

from why import FILES

from experiments.gameview import moves_from_record
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.features import nb_territory
from tron.optimized.rules import nb_step

BACK = (100, 75, 50, 40, 30, 20, 10, 5, 1, 0)
rows = [json.loads(x) for x in open(FILES[0].parent / "seals.jsonl")]
games = {json.loads(f.read_text())["seed"]: json.loads(f.read_text()) for f in FILES}
out = {a: [] for a in ("mm_brs_chambers", "mm_brs_fast")}
for seed, g in games.items():
    mine = [r for r in rows if r["seed"] == seed]
    board, heads, heading, alive, death = from_game(TronGame(n_riders=8, size=128, seed=seed))
    share = []
    for t, m in enumerate(moves_from_record({"moves": g["moves"]})):
        share.append((nb_territory(board, heads, alive), (board == 0).sum() / alive.sum(), alive.sum()))
        nb_step(board, heads, heading, alive, death, t, m.astype(np.int32))
    for r in mine:
        # the rider is the one whose rank row seals.py wrote: matched by its sealed turn and agent
        i = next(k for k, s in enumerate(g["seats"]) if s["sealed"] == r["turn"] + 1 and g["names"][k] == r["agent"]
                 and s["rank"] == r["rank"])
        if r["turn"] >= 100:
            out[r["agent"]].append([(share[r["turn"] - b][0][i], share[r["turn"] - b][0][i] / share[r["turn"] - b][1])
                                    for b in BACK])
for agent, x in out.items():
    x = np.array(x, float)
    print(agent, len(x), "seals: turns before, median territory, median of territory / fair share")
    for k, b in enumerate(BACK):
        print(f"  -{b:<4} {np.median(x[:, k, 0]):6.0f} {np.median(x[:, k, 1]):6.2f}")
