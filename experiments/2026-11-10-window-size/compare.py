"""How often each net's preferred move is the competition-level reference's (reference.py), on the same positions.

    python compare.py REFERENCE.jsonl [POSITIONS] NAME=NET.npz ...     # POSITIONS: reference.py's --positions

The positions are rebuilt exactly as reference.py drew them. Per net: agreement with the reference's majority move,
over all positions and over the stable ones (every reference run chose the same move), with a 95% interval
(resampling positions); and agreement on each phase of the game.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from agents.mcts.optimized import nb_net_input, nb_net_policy  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402
from reference import MOVES, positions  # noqa: E402

PHASES = ((0, 150), (150, 400), (400, 10 ** 6))


def main():
    want = int(sys.argv[2]) if sys.argv[2].isdigit() else 300           # reference.py --positions
    ref_path, nets = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    ref = {(r["game"], r["turn"], r["rider"]): r for r in map(json.loads, open(ref_path))}
    pos = [p for p in positions("leaf-value/run1", want) if (p[0], p[2], p[3]) in ref]    # as reference.py drew them
    loaded = {name: load_net(path) for name, path in nets.items()}
    rows = []
    for gid, seed, turn, me, board, heads, heading, alive in pos:
        r = ref[(gid, turn, me)]
        votes = [MOVES.index(m) for m in r["moves"]]
        major = int(np.bincount(votes, minlength=3).argmax())
        row = {"turn": turn, "stable": len(set(votes)) == 1, "ref": major}
        for name, (crop, weights) in loaded.items():
            row[name] = int(np.argmax(nb_net_policy(weights, nb_net_input(board, heads, heading, alive, me, crop))))
        rows.append(row)
    rng = np.random.default_rng(0)
    print(f"{len(rows)} positions ({sum(r['stable'] for r in rows)} stable: all reference runs agree)")
    for name in loaded:
        line = f"{name:12s}"
        for label, keep in (("all", lambda r: True), ("stable", lambda r: r["stable"])):
            hit = np.array([r[name] == r["ref"] for r in rows if keep(r)], float)
            boots = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(2000)]
            line += f"  {label} {hit.mean():.3f} [{np.percentile(boots, 2.5):.3f}; {np.percentile(boots, 97.5):.3f}]"
        for lo, hi in PHASES:
            hit = [r[name] == r["ref"] for r in rows if lo <= r["turn"] < hi]
            line += f"  turns {lo}-{hi if hi < 10 ** 6 else ''}: {np.mean(hit):.3f} (n={len(hit)})"
        print(line)
    base = next(iter(loaded))
    for name in list(loaded)[1:]:                  # paired: the same positions, each net against the first
        d = np.array([(r[name] == r["ref"]) - (r[base] == r["ref"]) for r in rows], float)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{name} minus {base}: {d.mean():+.3f} [{np.percentile(boots, 2.5):+.3f}; {np.percentile(boots, 97.5):+.3f}]")


if __name__ == "__main__":
    main()
