"""The sample index for the whole-board net (plan step 1): every search sample of the generation files, pointed at
its archived game, so the board features are rebuilt on the fly from the root CNN's per-game files
(`../2026-11-10-root-cnn/build.py`: when each cell was filled, every head and heading per turn).

    python samples.py OUT.npz [--games ~/lab-iacd-data/rootcnn/games]

Per sample: game (index into `games`), turn, rider, visits (3), the root's mean values (3), final place among the
riders alive (the value target, the search's scale), iterations and kind (policy only from full searches of at least
800 iterations, as the move nets), split (the game file's: 0 test, 1 validation, else training), territory (the
search's leaf value at the root position: the baseline the net's value must beat).
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tron import archive  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
SHARDS = {"loop/pilot": [H + "/pilot_desktop"], "loop/gen_001": [H + "/loop_gen1"], "loop/gen_002": [H + "/gen2_games"],
          "gen3-recipe/value_LP": [H + "/exp_value/LP", H + "/from_desktop_import/exp_value_LP"],
          "gen3-recipe/arm_A": [H + "/exp/A", H + "/exp_desktop/A"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--games", default=H + "/rootcnn/games")
    a = ap.parse_args()
    rows = archive.index()
    gid = {(r["source"], r.get("seed")): r["id"] for r in rows}
    games, cols = [], {k: [] for k in ("game", "turn", "rider", "visits", "q", "value", "iterations", "kind", "split", "territory")}
    for source, dirs in SHARDS.items():
        seen = set()
        for f in sorted(p for d in dirs for p in glob.glob(d + "/seed_*.npz")):
            seed = int(os.path.basename(f)[5:-4])
            if seed in seen or (source, seed) not in gid:
                continue
            seen.add(seed)
            g = gid[(source, seed)]
            gfile = Path(a.games) / f"{g}.npz"
            if not gfile.exists():
                continue
            with np.load(gfile) as gd:
                split = int(gd["seed"]) % 10
                alive = gd["alive"]
                final = gd["final"]
            with np.load(f) as d:
                turn, rider = d["turn"].astype(np.int32), d["rider"].astype(np.int32)
                n = len(turn)
                k = len(games)
                games.append(g)
                # the value target: the rider's place among the riders alive at that turn (1 best, 0 first out)
                al = alive[np.minimum(turn, len(alive) - 1)]
                better = ((final[None, :] < final[rider][:, None]) & al).sum(1) + \
                    0.5 * (((final[None, :] == final[rider][:, None]) & al).sum(1) - 1)
                a_ = al.sum(1)
                cols["game"].append(np.full(n, k, np.int16))
                cols["turn"].append(turn.astype(np.int16))
                cols["rider"].append(rider.astype(np.int8))
                cols["visits"].append(d["visits"].astype(np.int32))
                cols["q"].append(d["q"].astype(np.float16))
                cols["value"].append(((a_ - 1 - better) / np.maximum(1, a_ - 1)).astype(np.float32))
                cols["iterations"].append((d["iterations"] if "iterations" in d.files else np.full(n, 800)).astype(np.int16))
                cols["kind"].append((d["kind"] if "kind" in d.files else np.full(n, -1)).astype(np.int8))
                cols["split"].append(np.full(n, split, np.int8))
                cols["territory"].append(d["territory"].astype(np.float32))     # the search's leaf value at the root: the baseline
        print(f"{source}: {len(seen)} games", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(a.out, games=np.array(games), **out)
    sp = out["split"]
    print(f"{len(games)} games, {len(sp)} samples: train {np.sum(sp >= 2)}, val {np.sum(sp == 1)}, test {np.sum(sp == 0)}")


if __name__ == "__main__":
    main()
