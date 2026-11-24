"""Play the loop's games for its server (jobs.py), on as many cores as given, until stopped (Ctrl-C).

    python experiments/2026-11-22-node-mlp-loop/worker.py --server http://HOST:8765 --token TOKEN --name NAME --par 4

From the repository's root, on the loop's branch: the server refuses a checkout whose game or agent code differs from
the loop's. A job's MLP files are fetched once into ~/.cache/tron-loop. A game uses one core (its iterations are pinned:
a slower machine takes longer, it does not play worse); --par games at a time. Stopping (Ctrl-C) gives the games in
progress back to the server, which hands them to the next worker.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import jobs  # noqa: E402

CACHE = Path.home() / ".cache" / "tron-loop"
_FETCHING = threading.Lock()     # the slots start together and want the same file: one downloads, the others wait


def fetch(server, secret, sha):
    """A seat's file by its sha256, downloaded once and checked."""
    path = CACHE / f"{sha}.npz"
    with _FETCHING:
        if path.exists():
            return path
        status, body = jobs.request(server, f"/file/{sha}", secret, timeout=300)
        if status != 200:
            raise RuntimeError(f"file {sha}: {status}")
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(body)
        if jobs.sha256(tmp) != sha:
            tmp.unlink()
            raise RuntimeError(f"file {sha}: corrupt download")
        tmp.rename(path)
    return path


def command(job, out, python=sys.executable):
    """The game as paired_arms.sh plays it: one core, pinned iterations, sealed riders stop the game."""
    return [python, "-m", "tron.evaluate", *job["seats"], "--games", "1", "--seed", str(job["seed"]),
            "--stop-sealed", "--timeout", "300", "--max-turns", "2000", "--workers", "1", "--out", str(out)]


def environment(job, files):
    return {**os.environ, "PYTHONPATH": str(REPO), "MCTS_THREADS": "1", "NUMBA_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1", "MCTS_ITERATIONS": str(job["iters"]), **{k: str(v) for k, v in files.items()}}


def play(server, secret, job, python=sys.executable):
    """Play one job and send it back; the server's answer."""
    files = {var: fetch(server, secret, sha) for var, sha in job["env"].items()}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "game.json"
        done = subprocess.run(command(job, out, python), cwd=REPO, env=environment(job, files),
                              capture_output=True, text=True)
        if done.returncode != 0 or not out.exists():
            raise RuntimeError(f"game {job['id']} failed: {done.stderr[-1500:]}")
        body = json.dumps({"json": out.read_text(), "txt": done.stdout}).encode()
    status, answer = jobs.request(server, f"/result?id={quote(job['id'])}&worker={quote(job['worker'])}", secret, body, 300)
    return status, answer.decode()


PLAYING = {}                     # slot -> the job it plays, given back to the server when the worker stops
FAIL_WAIT = 60                   # seconds a slot waits after a failed game
MAX_FAILURES = 3                 # games failed in a row before a slot stops: this machine cannot play them (24 Nov)


def release_all(server, secret, only=None):
    """Give back every game in progress (Ctrl-C or a stop), or `only` that slot's (its game failed): the others get
    them now, not in LEASE hours."""
    for name, job_id_ in list(PLAYING.items()):
        if only is not None and name != only:
            continue
        try:
            jobs.request(server, f"/release?id={quote(job_id_)}&worker={quote(name)}", secret, b"", 10)
        except OSError:
            pass


def _interrupt(*_):
    """The first stop signal stops the worker; any further one is ignored from here on, so it cannot cut the games'
    giving back short (24 Nov: systemd's stop arrived twice and the laptop kept 14 games)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def give_back(server, secret):
    """Stopping: further stop signals (systemd's, a second Ctrl-C) are ignored while the games in progress go back; a
    second one arriving during the release once aborted it (23 Nov)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    release_all(server, secret)


def slot(server, secret, name, code, stop, python):
    failures = 0
    while not stop.is_set():
        try:
            status, body = jobs.request(server, f"/job?worker={quote(name)}&code={code}", secret)
        except OSError as e:
            print(f"{name}: server unreachable ({e}); retrying in 60 s", flush=True)
            stop.wait(60)
            continue
        if status == 204:
            stop.wait(60)
            continue
        if status in (403, 409):
            print(f"{name}: {status} {body.decode()}", flush=True)
            stop.set()
            return
        job = {**json.loads(body), "worker": name}
        started = time.time()
        print(f"{name}: playing {job['id']} ({job['iters']} iterations a move)", flush=True)
        PLAYING[name] = job["id"]
        try:
            status, answer = play(server, secret, job, python)
            print(f"{name}: {job['id']} done in {(time.time() - started) / 60:.0f} min: {status} {answer}",
                  flush=True)
            failures = 0
        except (RuntimeError, OSError) as e:
            print(f"{name}: {e}", flush=True)
            failures += 1
            release_all(server, secret, only=name)      # the next worker gets it now, not when its lease runs out
            if failures >= MAX_FAILURES:
                print(f"{name}: {failures} games failed in a row, this slot stops (they went back to the queue)",
                      flush=True)
                return
            stop.wait(FAIL_WAIT)
        finally:
            PLAYING.pop(name, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", default=os.environ.get("LOOP_TOKEN", ""))
    ap.add_argument("--name", default=socket.gethostname())
    ap.add_argument("--par", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    code = jobs.code_hash(REPO)
    print(f"{a.name}: {a.par} games at a time, code {code}, server {a.server}", flush=True)
    stop = threading.Event()
    threads = [threading.Thread(target=slot, args=(a.server, a.token, f"{a.name}/{k}", code, stop, a.python),
                                daemon=True) for k in range(a.par)]
    for t in threads:
        t.start()
    signal.signal(signal.SIGTERM, _interrupt)                    # a stop from systemd too
    signal.signal(signal.SIGINT, _interrupt)                     # Ctrl-C
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(5)
    except KeyboardInterrupt:
        stop.set()
        give_back(a.server, a.token)
        print("stopped: the games in progress went back to the queue", flush=True)


if __name__ == "__main__":
    main()
