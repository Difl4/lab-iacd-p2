"""The tournament: mm_fill and mm_ordering against the four MCTS (net0, net1, net2, no net) on several board sizes, one game per
process, PAR games at a time, resumable.

    nohup caffeinate -i python experiments/2026-11-10-mm-vs-mcts-sizes/run.py --wait-pid 1234 > /dev/null 2>&1 &

Run again with the same arguments at any time: a game whose file exists is not played again. A game the machine
slept through exits without a file (game.py) and goes back in the queue. `touch results/STOP` lets the running
games finish and starts no more.

The code is copied once to SNAPSHOT and every game runs from the copy, so editing or switching branches in the
repository while it runs changes nothing; --fresh-code copies it again (do it only before the first game).
Seats: one core each (MCTS_THREADS=1), as in experiments/ranking; the riders move one after another, so a game uses
one core at a time and PAR games run side by side.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT = Path.home() / ".cache" / "lab-iacd-p2" / "mm-vs-mcts-sizes"
SLEPT = 3
TRIES = 3          # failures other than a sleep before a game is given up


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(HERE / "results" / "run.log", "a") as f:
        f.write(line + "\n")


def snapshot(fresh):
    if fresh and SNAPSHOT.exists():
        shutil.rmtree(SNAPSHOT)
    if not SNAPSHOT.exists():
        skip = shutil.ignore_patterns("__pycache__")
        for folder in ("tron", "agents"):
            shutil.copytree(ROOT / folder, SNAPSHOT / folder, ignore=skip)
        (SNAPSHOT / "experiments").mkdir()
        shutil.copy(HERE / "game.py", SNAPSHOT / "experiments" / "game.py")
        log(f"code copied to {SNAPSHOT}")
    return SNAPSHOT


def env(code):
    weights = code / "agents" / "mcts" / "weights"
    e = dict(os.environ, PYTHONPATH=str(code), MCTS_THREADS="1", NUMBA_NUM_THREADS="1", MCTS_PUCT="1.0",
             MCTS_OPPONENTS="7", MCTS_NET=str(weights / "net0.npz"), MCTS_NET_B=str(weights / "net1.npz"),
             MCTS_NET_C=str(weights / "net2.npz"), MCTS_NET_D="")
    return e


def schedule(sizes, games, first):
    """Sizes interleaved, so a run stopped anywhere has about as many games of each."""
    return [(first + i, sizes[i % len(sizes)]) for i in range(games * len(sizes))]


def out_path(seed, size):
    return HERE / "results" / str(size) / f"seed_{seed}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 48, 64])
    ap.add_argument("--games", type=int, default=60, help="games per size")
    ap.add_argument("--first-seed", type=int, default=5_300_000)
    ap.add_argument("--par", type=int, default=6)
    ap.add_argument("--wait-pid", type=int, help="start only once this process has ended")
    ap.add_argument("--fresh-code", action="store_true")
    a = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    code = snapshot(a.fresh_code)                                # the code as it is now, not after the wait
    if a.wait_pid:
        log(f"waiting for process {a.wait_pid} to end")
        while True:
            try:
                os.kill(a.wait_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(30)
    e = env(code)
    subprocess.run([sys.executable, "experiments/game.py", "--warm"], cwd=code, env=e,
                   check=True)                                   # compile once, before games race for the cache
    queue = [job for job in schedule(a.sizes, a.games, a.first_seed) if not out_path(*job).exists()]
    log(f"{len(queue)} games to play, {a.par} at a time")
    running, failures = {}, {}
    while queue or running:
        while queue and len(running) < a.par and not (HERE / "results" / "STOP").exists():
            seed, size = queue.pop(0)
            out = out_path(seed, size)
            out.parent.mkdir(exist_ok=True)
            err = open(out.with_suffix(".err"), "w")
            p = subprocess.Popen(["nice", "-n", "5", sys.executable, "experiments/game.py", "--seed", str(seed),
                                  "--size", str(size), "--out", str(out)], cwd=code, env=e,
                                 stdout=subprocess.DEVNULL, stderr=err)
            running[p] = (seed, size, err, time.time())
        if (HERE / "results" / "STOP").exists() and not running:
            log("STOP found: no more games")
            break
        time.sleep(5)
        for p in [p for p in running if p.poll() is not None]:
            seed, size, err, start = running.pop(p)
            err.close()
            errfile = Path(err.name)
            if p.returncode == 0:
                errfile.unlink(missing_ok=True)
                done = sum(1 for s in a.sizes for _ in (HERE / "results" / str(s)).glob("seed_*.json"))
                log(f"seed {seed} {size}²: done in {(time.time() - start) / 60:.1f} min ({done} games saved)")
            elif p.returncode == SLEPT:
                log(f"seed {seed} {size}²: the machine slept; played again later")
                queue.append((seed, size))
            else:
                failures[seed] = failures.get(seed, 0) + 1
                log(f"seed {seed} {size}²: failed (code {p.returncode}, try {failures[seed]}), see {errfile.name}")
                if failures[seed] < TRIES:
                    queue.append((seed, size))
    log("finished")


if __name__ == "__main__":
    main()
