"""DAgger (Ross, Gordon & Bagnell 2011) for the window net: the net plays, the teacher (mm_brs_fast's territory search,
2 rounds) labels the positions the net itself reached, the net is trained again on everything so far, and gated.

    python dagger.py --start results/nets/w1.npz --rounds 2

Why: the window net w1 picks the teacher's move more often than territory on positions of territory's games, yet
loses its own games, where it makes twice as many large mistakes: it reaches positions it never trained on. DAgger
trains it on those. Unlike cycle.py the teacher is territory, not the net (whose own teaching made rl2 worse).

Round r (net N = the previous round's, or --start):
  1. generate.py: --games games of 8 mm_brs_value with N, depth 1 (results/games_dg{r}.jsonl, then gzipped)
  2. dataset.py: their positions and final places (results/data_dg{r}.npz)
  3. pairs.py: each of our moves valued by mm_brs_fast's search, 2 rounds deep (results/pairs_dg{r}.npz)
  4. add_windows.py: the windows of both (results/data_dg{r}_w.npz, results/pairs_dg{r}_w.npz)
  5. fit_window.py from N: data_d1_w + every data_dg_w, pairs_d2_w + every pairs_dg_w (results/nets/dg{r}.npz)
  6. run.py: dg{r} against mm_brs_fast, 200 games at depth 1 on the gates' seeds (8 200 000 on)
Each step's output is skipped when it exists, so a stopped run resumes.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def step(cmd, out, log):
    if Path(HERE / out).exists():
        print(f"skip (exists): {out}", file=log, flush=True)
        return
    print("$ " + " ".join(map(str, cmd)), file=log, flush=True)
    subprocess.run([str(c) for c in cmd], cwd=HERE, check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    net = a.start
    with open(HERE / "results" / "dagger.log", "a") as log:
        for r in range(1, a.rounds + 1):
            games = f"results/games_dg{r}.jsonl"
            data, pairs = f"results/data_dg{r}.npz", f"results/pairs_dg{r}.npz"
            data_w, pairs_w, out = f"results/data_dg{r}_w.npz", f"results/pairs_dg{r}_w.npz", f"results/nets/dg{r}.npz"
            if not (HERE / (games + ".gz")).exists():
                step([PY, "generate.py", games, "--games", a.games, "--depth", 1, "--agent", "mm_brs_value",
                      "--value", net, "--first-seed", 7_200_000 + 10_000 * r, "--workers", a.workers],
                     games + ".gz", log)
                subprocess.run(["gzip", "-9", games], cwd=HERE, check=True)
            games += ".gz"
            step([PY, "dataset.py", games, "--out", data], data, log)
            step([PY, "pairs.py", data, games, "--depth", 2, "--n", a.games, "--workers", a.workers, "--out", pairs],
                 pairs, log)
            step([PY, "add_windows.py", "data", data, games, "--workers", a.workers, "--out", data_w], data_w, log)
            step([PY, "add_windows.py", "pairs", pairs, games, "--workers", a.workers, "--out", pairs_w], pairs_w, log)
            datas = ["results/data_d1_w.npz", *(f"results/data_dg{k}_w.npz" for k in range(1, r + 1))]
            pairss = ["results/pairs_d2_w.npz", *(f"results/pairs_dg{k}_w.npz" for k in range(1, r + 1))]
            step([PY, "fit_window.py", *datas, "--pairs", *pairss, "--from", net, "--epochs", a.epochs, "--out", out],
                 out, log)
            step([PY, "run.py", "--label", f"dg{r}", "--value", out, "--depth", 1, "--games", 200,
                  "--first-seed", 8_200_000, "--workers", a.workers, "--keep", f"results/dg{r}_d1.jsonl"],
                 f"results/dg{r}_d1.jsonl", log)
            net = out
    print("dagger done")


if __name__ == "__main__":
    main()
