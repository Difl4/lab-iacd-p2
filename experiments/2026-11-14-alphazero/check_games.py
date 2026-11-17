"""Replays stored self-play games from their start and moves and checks every stored state, the final death turns
(sealed riders by the filler) and the places; also that visits exist only for active riders and hold at least the sims (a reused root keeps its earlier visits).

    python check_games.py DIR
"""
import sys
from pathlib import Path

import numpy as np

import game as G

files = sorted(Path(sys.argv[1]).glob("*.npz"))
bad, turns = 0, 0
for f in files:
    d = np.load(f)
    n, s = int(d["size"]), d["start"]
    R = len(s)
    st = dict(board=np.zeros((n, n), np.uint8), heads=s[:, :2].astype(np.int32).copy(), heading=s[:, 2].astype(np.int8).copy(),
              alive=np.ones(R, np.bool_), death=np.full(R, -1, np.int32), sealed=np.zeros(R, np.bool_),
              fixed=np.full(R, -1, np.int32), turn=0)
    st["board"][st["heads"][:, 0], st["heads"][:, 1]] = 1
    ok = True
    for t in range(len(d["moves"])):
        ok &= np.array_equal(np.packbits(st["board"].ravel()), d["bits"][t])
        ok &= np.array_equal(st["heads"], d["heads"][t]) and np.array_equal(st["alive"], d["alive"][t])
        ok &= np.array_equal(st["sealed"], d["sealed"][t])
        act = st["alive"] & ~st["sealed"]
        v = d["visits"][t]
        ok &= (v[~act] == 0).all() and (v[act].sum(1) >= int(d["sims"])).all()
        st["turn"] = G.step_active(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["death"],
                                   st["turn"], d["moves"][t].astype(np.int32))
        G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], st["turn"], True)
        turns += 1
    ok &= G.active_count(st["alive"], st["sealed"]) == 0
    dt = G.final_death(st["alive"], st["sealed"], st["death"], st["fixed"])
    ok &= np.array_equal(dt, d["death"]) and np.allclose(G.places(dt, np.ones(R, np.bool_)), d["places"])
    ok &= abs(d["places"].sum() - R / 2) < 1e-9
    bad += not ok
print(f"{len(files)} games, {turns} turns replayed, {bad} wrong ->", "OK" if bad == 0 and len(files) > 0 else "FAIL")
