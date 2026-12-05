"""Is a 3-round teacher worth a night? On a sample of positions the net reached (DAgger's games), how often the
3-round search (mm_brs_fast, territory leaves) picks a different move than the 2-round one, the 1-round one and the
window net's 1-round search, and how much those choices lose by the 3-round values.

    python deeper.py results/data_dg2.npz results/games_dg2.jsonl.gz --per-game 2 --net results/nets/dg2.npz

Every teacher is pairs.py's exact per-move BRS value (move_values) on the same positions: --per-game random positions
of each game (seed 0), labelled at depth 1, 2 and 3 with territory and at depth 1 with --net (the agent's own
choice at the gate's depth). A choice "differs" when it is not among the 3-round search's best moves; it is "clear"
when it loses at least --margin cells by the 3-round values, "fatal" when the 3-round search sees us die after it
but not after the best move. Positions with fewer than two moves that are not dead are left out (nothing to choose).
The table is printed and appended to results/deeper.jsonl.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fit import WIN  # noqa: E402

PY = sys.executable


def label(sample, games, depth, teacher, out, workers):
    if not (HERE / out).exists():
        cmd = [PY, "pairs.py", sample, *games, "--depth", str(depth), "--n", "100000", "--workers", str(workers),
               "--out", out]
        if teacher:
            cmd += ["--teacher", teacher]
        subprocess.run(cmd, cwd=HERE, check=True)
    return np.load(HERE / out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("games", nargs="+")
    ap.add_argument("--net", required=True)
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="dg2")
    a = ap.parse_args()
    d = np.load(a.data)
    rng = np.random.default_rng(0)
    rows = []
    for s in np.unique(d["seed"]):
        idx = np.flatnonzero(d["seed"] == s)
        rows += sorted(rng.choice(idx, min(a.per_game, len(idx)), replace=False).tolist())
    rows = np.array(rows)
    sample = f"results/deeper_{a.tag}_sample.npz"
    np.savez_compressed(HERE / sample, seed=d["seed"][rows], turn=d["turn"][rows], rider=d["rider"][rows])
    lab = {name: label(sample, a.games, depth, teacher, f"results/deeper_{a.tag}_{name}.npz", a.workers)
           for name, depth, teacher in (("d3", 3, ""), ("d2", 2, ""), ("d1", 1, ""), ("net1", 1, a.net))}
    key = lambda f: list(zip(f["seed"].tolist(), f["turn"].tolist(), f["rider"].tolist()))   # noqa: E731
    ref = key(lab["d3"])
    for name, f in lab.items():
        assert key(f) == ref, name
    v3, ok = lab["d3"]["values"], lab["d3"]["valid"]
    v3 = np.where(ok, v3, -np.inf)
    dead3 = v3 <= -WIN / 2
    keep = ((ok & ~dead3).sum(1) >= 2)
    best3 = v3.max(1)
    summary = {"data": a.data, "net": a.net, "positions": int(len(v3)), "with_a_choice": int(keep.sum()),
               "margin": a.margin, "choosers": {}}
    print(f"{len(v3)} positions, {keep.sum()} with a choice (two or more moves that the 3-round search does not see "
          f"kill us)\n")
    print(f"{'chooser':<26}{'differs':>9}{'clear':>9}{'fatal':>9}{'mean loss (cells)':>20}")
    names = {"d2": "territory, 2 rounds", "d1": "territory, 1 round", "net1": "net, 1 round"}
    for name in ("d2", "d1", "net1"):
        v = np.where(ok, lab[name]["values"], -np.inf)
        pick = v.argmax(1)
        got = v3[np.arange(len(v3)), pick]
        loss = np.where(dead3[np.arange(len(v3)), pick], np.nan, best3 - got)[keep]
        differs = (got < best3)[keep]
        clear = ((best3 - got) >= a.margin)[keep]
        fatal = (dead3[np.arange(len(v3)), pick] & ~(best3 <= -WIN / 2))[keep]
        r = {"differs": round(float(differs.mean()), 4), "clear": round(float(clear.mean()), 4),
             "fatal": round(float(fatal.mean()), 4), "mean_loss_not_fatal": round(float(np.nanmean(loss)), 2)}
        summary["choosers"][name] = r
        print(f"{names[name]:<26}{r['differs']:>9.1%}{r['clear']:>9.1%}{r['fatal']:>9.1%}"
              f"{r['mean_loss_not_fatal']:>20.1f}")
    print(json.dumps(summary))
    with open(HERE / "results" / "deeper.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
