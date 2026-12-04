"""Our arena games (tron.evaluate JSON: seed, lineup, one F/L/R letter per rider per turn, results) -> the
staff_rootcnn arrays (heads, heading, alive per turn; laid = the turn each cell was taken; who = its rider; final =
the result's rank), so value_data.py can read them (1 Dec: the value head needs more games than the 88 staff ones).
Checked per game: every rider's death turn in the replay equals the result's `survived` (riders alive at the end
excepted), else the game is refused.
usage: arena_convert.py OUT_DIR GAME.json [GAME.json ...]   (appends OUT_DIR/meta.json entries keyed by seed)"""
import json, os, sys
import numpy as np
from tron.engine import TronGame
from tron.encoding import from_game
from tron.optimized.rules import nb_step
from tron.optimized.features import nb_voronoi_owner   # main_tree_stack: equal to the training's owner (test_trail_cnn)

LETTER = {"F": 0, "L": 1, "R": 2, "-": 0}      # "-": a dead rider (not moved)
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
meta_path = f"{out}/meta.json"
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
for path in sys.argv[2:]:
    d = json.load(open(path)); seed = int(d["seeds"][0]); gid = f"a{seed}"
    if gid in meta:
        continue
    moves = d["moves"][0]; lineup = d["lineup"]; res = d["results"][0]; R = len(lineup)
    board, heads, heading, alive, death = from_game(TronGame(n_riders=R, size=d["size"], seed=seed))
    n = board.shape[0]
    laid = np.full((n, n), -1, np.int16); who = np.full((n, n), -1, np.int8)
    for i in range(R):
        laid[heads[i, 0], heads[i, 1]] = 0; who[heads[i, 0], heads[i, 1]] = i
    T = len(moves)
    H = np.zeros((T + 1, R, 2), np.int16); D = np.zeros((T + 1, R), np.int8); A = np.zeros((T + 1, R), np.bool_)
    turn = 0; vor = []
    for t in range(T):
        H[t], D[t], A[t] = heads, heading, alive
        if t % 10 == 0:                                   # the owner map every 10 turns, as build.py stores it (transfer.py reads it)
            vor.append(np.asarray(nb_voronoi_owner(board.astype(np.uint8), heads.astype(np.int32), alive)).astype(np.int8))
        was = alive.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, np.array([LETTER[c] for c in moves[t]], np.int32))
        for i in np.flatnonzero(was):
            if laid[heads[i, 0], heads[i, 1]] < 0:
                laid[heads[i, 0], heads[i, 1]] = turn; who[heads[i, 0], heads[i, 1]] = i
    H[T], D[T], A[T] = heads, heading, alive
    bad = [i for i in range(R) if not alive[i] and int(death[i]) != int(res[i]["survived"])]
    if bad:
        print(path, "REFUSED: death turns differ for riders", bad, [(int(death[i]), res[i]["survived"]) for i in bad], flush=True)
        continue
    np.savez_compressed(f"{out}/{gid}.npz", heads=H, heading=D, alive=A, laid=laid, who=who, vor=np.stack(vor),
                        final=np.array([r["rank"] for r in res], float))
    meta[gid] = dict(date=os.environ.get("DATE_PREFIX", "arena") + (f"{seed:09d}" if os.environ.get("DATE_PREFIX") else ""), seats=lineup, ours=-1, riders=R, source=os.path.dirname(path))
    print(path, gid, T, "turns", flush=True)
json.dump(meta, open(meta_path + ".tmp", "w"), indent=0); os.replace(meta_path + ".tmp", meta_path)
