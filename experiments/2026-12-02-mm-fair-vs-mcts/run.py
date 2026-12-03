"""The games of game.py, one at a time (the MCTS uses every core), only on AC power (unless --battery), from a copy of the code.

    nohup caffeinate -is python experiments/2026-12-02-mm-fair-vs-mcts/run.py --games 4 > /dev/null 2>&1 &

Run again to resume: saved games are not played again. `touch results/STOP` starts no more games.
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
CODE = Path.home() / ".cache" / "lab-iacd-p2" / "mm-fair-vs-mcts"
RESULTS = HERE / "results"


def log(msg):
    with open(RESULTS / "run.log", "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=6_500_000)
    ap.add_argument("--battery", action="store_true", help="do not wait for AC power")
    a = ap.parse_args()
    if not CODE.exists():                                        # as it is now, whatever is edited later
        skip = shutil.ignore_patterns("__pycache__")
        for folder in ("tron", "agents", "submission"):
            shutil.copytree(ROOT / folder, CODE / folder, ignore=skip)
        shutil.copy(ROOT / "play.py", CODE)
        (CODE / "experiments").mkdir()
        shutil.copy(HERE / "game.py", CODE / "experiments")
    queue = [s for s in range(a.first_seed, a.first_seed + a.games) if not (RESULTS / f"seed_{s}.json").exists()]
    log(f"{len(queue)} games to play")
    tries = 0
    while queue and tries < 3 * a.games and not (RESULTS / "STOP").exists():
        while not a.battery and "AC Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
            log("on battery: waiting for AC power")
            time.sleep(60)
        seed, start = queue.pop(0), time.time()
        log(f"seed {seed}: started")
        with open(RESULTS / f"seed_{seed}.err", "w") as err:
            code = subprocess.run([sys.executable, "experiments/game.py", "--seed", str(seed), "--out",
                                   str(RESULTS / f"seed_{seed}.json")], cwd=CODE,
                                  env=dict(os.environ, PYTHONPATH=str(CODE)), stderr=err).returncode
        log(f"seed {seed}: exit code {code} after {(time.time() - start) / 60:.0f} min")
        if code:
            tries += 1
            queue.append(seed)
        else:
            (RESULTS / f"seed_{seed}.err").unlink()
    log("finished")


if __name__ == "__main__":
    main()
