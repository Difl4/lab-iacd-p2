"""The loop's games as jobs any machine can take (23 Nov, Tiago: colleagues help with the generation): the loop queues
each game it needs, a worker (worker.py) anywhere takes the next one, plays it as paired_arms.sh would and sends back
the game file, which lands where the loop reads it. Every game pins its iterations, so a slower machine plays the
same game later, not a weaker one.

    python jobs.py serve --root ROOT [--port 8765]       # the server, beside the loop (ROOT/queue/token: the token)
    python jobs.py token --root ROOT --name NAME [--revoke]   # a person's token (no restart needed)
    python jobs.py status --server URL                   # who is playing what

Over HTTP, every request with the header X-Token (the owner's or a person's, ROOT/queue/tokens.json):
    GET  /job?worker=W&code=H   a job (200), none now (204), or this checkout plays other code (409)
    GET  /file/<sha256>          a file a seat reads (the MLP weights)
    POST /result?id=I&worker=W   {"json": game file, "txt": its table}: checked (seed, seats) and written
    POST /release?id=I&worker=W  a game W stopped playing goes back to the queue now
    GET  /status                 jobs waiting, leased (by whom, since when), games done by each worker

ROOT/queue/jobs/<id>.json waits until its game exists; ROOT/queue/files.json maps a sha256 to a file; a lease that
runs out (LEASE seconds) puts the job back, and a second result for one game is ignored.
"""
import argparse
import hashlib
import json
import os
import secrets
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEASE = 8 * 3600                 # the slowest MacBook's gate game, with margin (a laptop core: ~2 h at 4000 iterations)


def seats(arms, seed):
    """The 16 seats of a game, as paired_arms.sh seats them: the arms repeated, rotated by seed % 16."""
    s = (list(arms) * 16)[:16]
    k = seed % 16
    return s[k:] + s[:k]


def code_hash(repo=REPO):
    """What a game depends on: the game, the agents (their weights too) and this loop's seats (agent.py); not the
    loop, the server or the worker, so a fix to them leaves the workers playing."""
    repo = Path(repo)
    files = [p for folder in ("tron", "agents") for p in (repo / folder).rglob("*")
             if p.is_file() and p.suffix in (".py", ".npz", ".json", ".pt") and "__pycache__" not in p.parts]
    files.append(repo / "experiments" / HERE.name / "agent.py")
    digest = hashlib.sha256()
    for p in sorted(files, key=lambda p: p.relative_to(repo).as_posix()):
        digest.update(p.relative_to(repo).as_posix().encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()[:16]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def queue_dir(root):
    return Path(root) / "queue"


def token(root):
    """The loop owner's secret, made on first use (ROOT/queue/token, readable by its owner only)."""
    path = queue_dir(root) / "token"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24))
        path.chmod(0o600)
    return path.read_text().strip()


def _tokens_path(root):
    return queue_dir(root) / "tokens.json"


def tokens(root):
    """{name: secret}: the owner's and one per person helping (ROOT/queue/tokens.json), read at every request so a
    token given or revoked needs no restart."""
    path = _tokens_path(root)
    people = json.loads(path.read_text()) if path.exists() else {}
    return {"owner": token(root), **people}


def give(root, name, revoke=False):
    """A person's token, made if new; with revoke, removed (None)."""
    path = _tokens_path(root)
    people = json.loads(path.read_text()) if path.exists() else {}
    if revoke:
        people.pop(name, None)
    elif name not in people:
        people[name] = secrets.token_urlsafe(24)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(people, indent=1))
    tmp.chmod(0o600)
    tmp.rename(path)
    return people.get(name)


def job_id(out_rel, seed):
    return f"{out_rel.replace('/', '__')}__{seed}"


def enqueue(root, out_rel, first, n, arms, env, iters):
    """Queue the games of seeds first..first+n-1 not yet played; env {VAR: file} names files the seats read."""
    q = queue_dir(root)
    (q / "jobs").mkdir(parents=True, exist_ok=True)
    files = json.loads((q / "files.json").read_text()) if (q / "files.json").exists() else {}
    shas = {}
    for var, path in env.items():
        shas[var] = sha256(path)
        files[shas[var]] = str(Path(path).resolve())
    tmp = q / "files.json.tmp"
    tmp.write_text(json.dumps(files, indent=1))
    tmp.rename(q / "files.json")
    queued = 0
    for seed in range(first, first + n):
        if (Path(root) / out_rel / f"seed_{seed}.json").exists():
            continue
        job = {"id": job_id(out_rel, seed), "out_rel": out_rel, "seed": seed, "seats": seats(arms.split(), seed),
               "iters": iters, "env": shas}
        path = q / "jobs" / f"{job['id']}.json"
        if not path.exists():
            path.write_text(json.dumps(job))
        queued += 1
    return queued


def wait(root, out_rel, first, n, poll=30, stop=lambda: False):
    """Until every game of the batch exists (or stop()); the game files there."""
    out = Path(root) / out_rel
    want = [out / f"seed_{s}.json" for s in range(first, first + n)]
    while not all(p.exists() for p in want) and not stop():
        time.sleep(poll)
    return sorted(p for p in want if p.exists())


class Queue:
    """The jobs on disk and the leases in memory (a restart forgets them: a job may be played twice, kept once)."""

    def __init__(self, root, code, lease=LEASE):
        self.root, self.code, self.lease = Path(root), code, lease
        self.leases = {}                                    # id -> (worker, since)
        self.lock = threading.Lock()

    def jobs(self):
        return sorted((queue_dir(self.root) / "jobs").glob("*.json"))

    def take(self, worker):
        with self.lock:
            now = time.time()
            for path in self.jobs():
                job = json.loads(path.read_text())
                if (self.root / job["out_rel"] / f"seed_{job['seed']}.json").exists():
                    path.unlink(missing_ok=True)
                    continue
                held = self.leases.get(job["id"])
                if held and now - held[1] < self.lease:
                    continue
                self.leases[job["id"]] = (worker, now)
                return {**job, "lease_s": self.lease}
            return None

    def release(self, job_id_, worker):
        """A worker gives back a game it stopped playing: the next worker gets it now, not when the lease runs out.
        Only the worker that holds it can."""
        with self.lock:
            held = self.leases.get(job_id_)
            if held and held[0] == worker:
                del self.leases[job_id_]
                return True
            return False

    def file(self, sha):
        files = json.loads((queue_dir(self.root) / "files.json").read_text())
        return Path(files[sha]) if sha in files else None

    def finish(self, job_id_, worker, body):
        """Check a returned game against its job and write it; (status, message)."""
        path = queue_dir(self.root) / "jobs" / f"{job_id_}.json"
        if not path.exists():
            return 200, "already played"
        job = json.loads(path.read_text())
        try:
            game = json.loads(body["json"])
            lineup = list(game["lineup"])
            results = game["results"]
        except (KeyError, TypeError, ValueError) as e:
            return 400, f"not a game file: {e}"
        if lineup != job["seats"] or len(results) != 1 or game.get("seeds", [job["seed"]]) != [job["seed"]]:
            return 400, "the game does not match its job (seats or seed)"
        out = self.root / job["out_rel"]
        out.mkdir(parents=True, exist_ok=True)
        for ext, text in (("txt", body.get("txt", "")), ("json", body["json"])):   # the .json last: it marks done
            tmp = out / f"seed_{job['seed']}.{ext}.part"
            tmp.write_text(text)
            tmp.rename(out / f"seed_{job['seed']}.{ext}")
        with self.lock:
            path.unlink(missing_ok=True)
            self.leases.pop(job_id_, None)
            with open(queue_dir(self.root) / "done.log", "a") as f:
                f.write(json.dumps({"id": job_id_, "worker": worker, "at": time.time()}) + "\n")
        return 200, "kept"

    def status(self):
        done = {}
        log = queue_dir(self.root) / "done.log"
        for line in (log.read_text().splitlines() if log.exists() else []):
            w = json.loads(line)["worker"]
            done[w] = done.get(w, 0) + 1
        now = time.time()
        with self.lock:
            leased = {i: {"worker": w, "minutes": round((now - t) / 60)} for i, (w, t) in self.leases.items()
                      if now - t < self.lease}
        return {"code": self.code, "waiting": len(self.jobs()) - len(leased), "leased": leased, "done": done}


def handler(queue, root):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body=b"", kind="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self):
            given = self.headers.get("X-Token", "")
            if any(secrets.compare_digest(given, t) for t in tokens(root).values()):
                return True
            self._send(403, "bad token")
            return False

        def do_GET(self):
            if not self._allowed():
                return
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/job":
                if q.get("code") != queue.code:
                    return self._send(409, f"this checkout plays other code ({q.get('code')}); the loop's is "
                                           f"{queue.code}: update the branch, then start again")
                job = queue.take(q.get("worker", "?"))
                return self._send(200, job) if job else self._send(204)
            if url.path.startswith("/file/"):
                path = queue.file(url.path.rsplit("/", 1)[1])
                return self._send(200, path.read_bytes(), "application/octet-stream") if path else self._send(404)
            if url.path == "/status":
                return self._send(200, queue.status())
            self._send(404)

        def do_POST(self):
            if not self._allowed():
                return
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/release":
                return self._send(200, "released" if queue.release(q.get("id", ""), q.get("worker", "?")) else
                                  "not yours")
            if url.path != "/result":
                return self._send(404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                return self._send(400, "not JSON")
            status, message = queue.finish(q.get("id", ""), q.get("worker", "?"), body)
            self._send(status, message)

        def log_message(self, *args):
            pass

    return Handler


def serve(root, host="0.0.0.0", port=8765, code=None, lease=LEASE):
    """The server (not started); .serve_forever() runs it."""
    queue = Queue(root, code or code_hash(), lease)
    (queue_dir(root) / "jobs").mkdir(parents=True, exist_ok=True)
    token(root)
    return ThreadingHTTPServer((host, port), handler(queue, root))


def request(server, path, secret, data=None, timeout=60):
    """(status, body bytes) from the server."""
    req = urllib.request.Request(server.rstrip("/") + path, data=data, headers={"X-Token": secret})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--root", required=True)
    s.add_argument("--port", type=int, default=8765)
    k = sub.add_parser("token")
    k.add_argument("--root", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--revoke", action="store_true")
    t = sub.add_parser("status")
    t.add_argument("--server", required=True)
    t.add_argument("--token", default=os.environ.get("LOOP_TOKEN", ""))
    a = ap.parse_args()
    if a.cmd == "token":
        given = give(a.root, a.name, a.revoke)
        print(f"{a.name}: revoked" if a.revoke else f"{a.name}: {given}")
        return
    if a.cmd == "serve":
        server = serve(a.root, port=a.port)
        print(f"serving {a.root} on :{a.port}, code {server.RequestHandlerClass and code_hash()}", flush=True)
        server.serve_forever()
    else:
        status, body = request(a.server, "/status", a.token)
        print(json.dumps(json.loads(body), indent=1) if status == 200 else f"{status} {body.decode()}")


if __name__ == "__main__":
    sys.exit(main())
