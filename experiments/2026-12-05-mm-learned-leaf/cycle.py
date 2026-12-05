"""The full RL cycle (Expert Iteration's loop, Anthony, Tian & Barber 2017, with the minimax as the expert): each round
plays new games with the current net, labels their positions with the net's own deeper search, trains the next net on
everything gathered so far and gates it against mm_brs_fast.

    python cycle.py --start results/nets/c1_warm.npz --rounds 2

Round r (net N = the previous round's, or --start):
  1. generate.py: --games games of 8 mm_brs_value with N, at --depth (results/games_rl{r}.jsonl, then gzipped)
  2. dataset.py: their positions and final places (results/data_rl{r}.npz)
  3. pairs.py --teacher N: each of our moves valued by mm_brs_value's search with N, --teacher-depth rounds deep: the
     net teaches itself from its own deeper search (results/pairs_rl{r}.npz)
  4. fit.py, from N: the final place on data_d1 and every data_rl so far, the comparison loss on pairs_d2 (territory's
     teacher, the start) and every pairs_rl so far (results/nets/rl{r}.npz)
  5. run.py: rl{r} against mm_brs_fast, 200 games at depth 1 on the seeds of every other gate (8 200 000 on)
Each step's output is skipped when it exists, so a stopped cycle resumes.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def step(cmd, out, log):
    if Path(out).exists():
        print(f"skip (exists): {out}", file=log, flush=True)
        return
    print("$ " + " ".join(map(str, cmd)), file=log, flush=True)
    subprocess.run([str(c) for c in cmd], cwd=HERE, check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--teacher-depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--margin-place", type=float, default=0.005, help="fit.py's, for the net teacher's pairs")
    a = ap.parse_args()
    r_ = HERE / "results"
    net = a.start
    with open(r_ / "cycle.log", "a") as log:
        for r in range(1, a.rounds + 1):
            games, data, pairs, out = (f"results/games_rl{r}.jsonl", f"results/data_rl{r}.npz",
                                       f"results/pairs_rl{r}.npz", f"results/nets/rl{r}.npz")
            if not Path(HERE / (games + ".gz")).exists():
                step([PY, "generate.py", games, "--games", a.games, "--depth", a.depth, "--agent", "mm_brs_value",
                      "--value", net, "--first-seed", 7_100_000 + 10_000 * r, "--workers", a.workers],
                     HERE / (games + ".gz"), log)
                subprocess.run(["gzip", "-9", games], cwd=HERE, check=True)
            games += ".gz"
            step([PY, "dataset.py", games, "--out", data], HERE / data, log)
            step([PY, "pairs.py", data, games, "--teacher", net, "--depth", a.teacher_depth, "--n", a.games,
                  "--workers", a.workers, "--out", pairs], HERE / pairs, log)
            datas = ["results/data_d1.npz", *(f"results/data_rl{k}.npz" for k in range(1, r + 1))]
            pairss = ["results/pairs_d2.npz", *(f"results/pairs_rl{k}.npz" for k in range(1, r + 1))]
            step([PY, "fit.py", *datas, "--init", "warm", "--from", net, "--pairs", *pairss, "--epochs", a.epochs,
                  "--margin-place", a.margin_place,
                  "--out", out], HERE / out, log)
            step([PY, "run.py", "--label", f"rl{r}", "--value", out, "--depth", 1, "--games", 200,
                  "--first-seed", 8_200_000, "--workers", a.workers, "--keep", f"results/rl{r}_d1.jsonl"],
                 HERE / f"results/rl{r}_d1.jsonl", log)
            net = out
    print("cycle done")


if __name__ == "__main__":
    main()
