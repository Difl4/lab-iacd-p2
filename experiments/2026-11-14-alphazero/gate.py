"""Gate of the pilot: the AZ net + search against our MCTS (main: net1, 800 iterations, 1 thread) on SIZE boards,
RIDERS riders, half the seats each, seats shuffled by seed. Per game: mean rank of the AZ seats minus mean rank of
ours (negative = AZ better), with a bootstrap interval; every game stored whole in OUT/ (tron.evaluate's report).

    AZ_NET=run1/nets/v0010.pt python gate.py OUT.json --games 40 --size 32 --riders 4 [--seed 7000000]
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game  # noqa: E402,F401  (puts the repo on the path)

os.environ.setdefault("MCTS_ITERATIONS", "800"); os.environ.setdefault("MCTS_THREADS", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--size", type=int, default=32); ap.add_argument("--riders", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7_000_000)
    a = ap.parse_args()
    from tron.evaluate import evaluate
    AZ, OURS = "az_agent:play", "agents.mcts.play:play"
    diffs, t0, games = [], time.time(), []
    for g in range(a.games):
        seed = a.seed + g
        lineup = [AZ, OURS] * (a.riders // 2)
        random.Random(seed).shuffle(lineup)
        rep = evaluate({AZ: AZ, OURS: OURS}, lineup, games=1, size=a.size, seed=seed, timeout=5.0, workers=1,
                       stop_sealed=True)
        gd = Path(a.out).with_suffix(""); gd.mkdir(parents=True, exist_ok=True); rep.save(gd / f"seed_{seed}.json")
        r = np.array([s["rank"] for s in rep.results[0]], float); lu = np.array(lineup)
        diffs.append(r[lu == AZ].mean() - r[lu == OURS].mean())
        m = np.mean(diffs); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(diffs, len(diffs))) for _ in range(2000)]
        print(f"game {g + 1}: AZ - ours {diffs[-1]:+.2f}; mean {m:+.3f} [{np.percentile(bs, 2.5):+.3f}, "
              f"{np.percentile(bs, 97.5):+.3f}] ({time.time() - t0:.0f} s)", flush=True)
    json.dump({"net": os.environ.get("AZ_NET"), "sims": os.environ.get("AZ_SIMS", "64"), "diffs": diffs,
               "seeds": [a.seed + g for g in range(a.games)]}, open(a.out, "w"))


if __name__ == "__main__":
    main()
