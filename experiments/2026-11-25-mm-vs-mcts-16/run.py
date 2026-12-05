"""The tournament: mm_mpmix, mm_maxn, mm_brs and mm_offensive among twelve copies of the submitted MCTS, 16 riders on
128², 1 s per move, one game at a time (the MCTS searches on every core), resumable.

    nohup caffeinate -is python experiments/2026-11-25-mm-vs-mcts-16/run.py --start-at 00:30 > /dev/null 2>&1 &

Run again with the same arguments at any time: a game whose file exists is not played again. A game the machine
slept through exits without a file (game.py) and goes back in the queue. `touch results/STOP` lets the running game
finish and starts no more.

Before the first game it waits until --start-at (HH:MM, the next time that clock time comes), until every --wait-pid has ended and the machine is idle (1-minute load average below
--max-load for two checks in a row), and it checks the load again before every game: another job on the cores would
take time from the MCTS and from the clocks.

The code is the committed one (`git archive` of --commit, default HEAD), copied once to SNAPSHOT: edits not yet
committed do not enter the tournament, and editing or switching branches while it runs changes nothing. --fresh-code
copies it again (do it only before the first game).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT = Path.home() / ".cache" / "lab-iacd-p2" / "mm-vs-mcts-16"
SLEPT = 3
TRIES = 3          # failures other than a sleep before a game is given up


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(HERE / "results" / "run.log", "a") as f:
        f.write(line + "\n")


def snapshot(fresh, commit):
    if fresh and SNAPSHOT.exists():
        shutil.rmtree(SNAPSHOT)
    if not SNAPSHOT.exists():
        sha = subprocess.run(["git", "rev-parse", commit], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        SNAPSHOT.mkdir(parents=True)
        archive = subprocess.run(["git", "archive", sha, "tron", "agents", "play.py"], cwd=ROOT,
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(SNAPSHOT)], input=archive, check=True)
        (SNAPSHOT / "experiments").mkdir()
        shutil.copy(HERE / "game.py", SNAPSHOT / "experiments" / "game.py")
        (SNAPSHOT / "COMMIT").write_text(sha + "\n")
        log(f"code of commit {sha[:10]} copied to {SNAPSHOT}")
    return SNAPSHOT


def running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_idle(max_load, quiet=False):
    """Back once the 1-minute load average is below max_load on two checks a minute apart."""
    calm, said = 0, quiet
    while calm < 2:
        load = os.getloadavg()[0]
        calm = calm + 1 if load < max_load else 0
        if calm == 0 and not said:
            log(f"load {load:.1f} >= {max_load}: waiting for the machine to be free")
            said = True
        if calm < 2:
            time.sleep(60)


def out_path(seed):
    return HERE / "results" / f"seed_{seed}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--first-seed", type=int, default=6_200_000)
    ap.add_argument("--wait-pid", type=int, nargs="*", default=[], help="start only once these processes have ended")
    ap.add_argument("--max-load", type=float, default=3.0, help="start a game only below this 1-minute load average")
    ap.add_argument("--start-at", help="HH:MM: start no game before the next time this clock time comes")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--fresh-code", action="store_true")
    a = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    code = snapshot(a.fresh_code, a.commit)                      # the code as it is now, not after the wait
    if a.start_at:
        hour, minute = map(int, a.start_at.split(":"))
        now = datetime.now()
        start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if start <= now:
            start += timedelta(days=1)
        log(f"waiting until {start:%Y-%m-%d %H:%M}")
        while datetime.now() < start:
            time.sleep(30)
    waiting = [pid for pid in a.wait_pid if running(pid)]
    if waiting:
        log(f"waiting for processes {waiting} to end")
        while any(running(pid) for pid in waiting):
            time.sleep(60)
        log("those processes have ended")
    wait_idle(a.max_load)
    e = dict(os.environ, PYTHONPATH=str(code))
    subprocess.run([sys.executable, "experiments/game.py", "--warm"], cwd=code, env=e, check=True)
    queue = [seed for seed in range(a.first_seed, a.first_seed + a.games) if not out_path(seed).exists()]
    log(f"{len(queue)} games to play, one at a time")
    failures = {}
    while queue:
        if (HERE / "results" / "STOP").exists():
            log("STOP found: no more games")
            break
        wait_idle(a.max_load)
        seed = queue.pop(0)
        out = out_path(seed)
        errfile = out.with_suffix(".err")
        start = time.time()
        with open(errfile, "w") as err:
            p = subprocess.run([sys.executable, "experiments/game.py", "--seed", str(seed), "--out", str(out)],
                               cwd=code, env=e, stdout=subprocess.DEVNULL, stderr=err)
        if p.returncode == 0:
            errfile.unlink(missing_ok=True)
            done = len(list((HERE / "results").glob("seed_*.json")))
            log(f"seed {seed}: done in {(time.time() - start) / 60:.1f} min ({done} games saved)")
        elif p.returncode == SLEPT:
            log(f"seed {seed}: the machine slept or was starved; played again later")
            queue.append(seed)
        else:
            failures[seed] = failures.get(seed, 0) + 1
            log(f"seed {seed}: failed (code {p.returncode}, try {failures[seed]}), see {errfile.name}")
            if failures[seed] < TRIES:
                queue.append(seed)
    log("finished")


if __name__ == "__main__":
    main()
