"""Expert iteration with the MLP at every node (22 Nov, Tiago): the agent's own search, with the MLP's priors at every
node, labels positions of its own games; a new MLP learns those values; it becomes the next teacher if it is not
behind the current one in paired games. One generation per call, each step resumable from its outputs:

  1 games    self-play: SELFPLAY games, 16 seats of agent:play with the current MLP, ITERS_PLAY iterations a move, one
             core a game, spread over the hosts (tron.evaluate --out, every move stored)
  2 labels   label.py: PER_GAME positions a game, the teacher's search (the current MLP) at ITERS_LABEL iterations
  3 feat     fovea.py (../2026-11-13-foveated-mlp/fovea; run from FOVEA_DIR, the data folder's working copy), the u4
             layout with drift 10 (the shipped MLP's)
  4 train    fovea_train.py on the base games (the 340 loop games: BASE_SPLIT, BASE_FEAT) and every generation's labels,
             value targets tau .01, SEEDS seeds on this host's GPU (CPU if none)
  5 export   the seed with the best half-A score (the reference set; half B left for reading) -> gen_NNN/mlp.npz
  6 gate     GATE games: agent:play (the candidate) vs agent:play_b (the current), 8 seats each, ITERS_GATE
             iterations a move, one core a game, over the hosts
  7 decide   places gained per game (candidate - current, > 0 = ahead), 95% t interval. PROMOTE if the mean is
             > 0: the candidate becomes the current MLP. A SUBMISSION candidate only if the lower bound is > 0 as
             well, and then only after 8-worker games (decided by a person, not here).

    python loop.py [--root ~/lab-iacd-data/nodeloop] [--config loop.json]        # the next generation
    python loop.py --status

ROOT/loop.json (written with the defaults on the first call, read again at every generation): the settings above
and the hosts, each
{"name", "ssh" (null: this machine), "code" (this repository there), "python", "data" (ROOT there), "par", "cpus"};
"queue": true plays the games through jobs.py's server instead (worker.py on any machine), and hosts[0] is then only
this machine's labelling workers.
ROOT/state.json: the current MLP and every generation's result. Stop: touch ROOT/HALT (checked between steps).
"""
import argparse
import json
import math
import os
import shlex
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEAT = "experiments.2026-11-22-node-mlp-loop.agent"
DEFAULTS = {
    "selfplay": 40, "iters_play": 800, "per_game": 300, "iters_label": 1600, "seeds": 3, "passes": 30,
    "gate": 48, "iters_gate": 4000, "first_seed": 9900000,
    "base_split": str(Path.home() / "lab-iacd-data/varied/split_loop340"),
    "base_feat": str(Path.home() / "lab-iacd-data/fovea/data_u4_drift_k8s"), "base_games": 340,
    "fovea_dir": str(Path.home() / "lab-iacd-data/fovea"),
    "base_children": str(Path.home() / "lab-iacd-data/nodeloop/value_check"), "base_children_games": 150,
    "hosts": [{"name": "laptop", "ssh": None, "code": str(REPO), "python": sys.executable, "data": None, "par": 4,
               "cpus": "0,2,4,6"}],
}
T975 = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
        (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]


def log(root, text):
    line = f"{time.strftime('%d %b %H:%M:%S')} {text}"
    print(line, flush=True)
    with open(root / "loop.log", "a") as f:
        f.write(line + "\n")


def halted(root):
    return (root / "HALT").exists()


def run(cmd, env=None, host=None, cwd=None):
    """A command here, or on a host by ssh (cmd a string for the remote shell then)."""
    if host and host.get("ssh"):
        return subprocess.run(["ssh", host["ssh"], cmd], check=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, env={**os.environ, **(env or {})}, cwd=cwd)


def data_of(host, root):
    return Path(host.get("data") or root)


def remote_path(value, root, host):
    """A file a seat reads, as that host sees it: under ROOT -> under the host's data folder, under this repository
    -> under the host's code; anything else (or a local host) unchanged."""
    if not value or not host.get("ssh"):
        return value
    p = Path(value)
    for base, there in ((Path(root), data_of(host, root)), (REPO, Path(host["code"]))):
        if p.is_relative_to(base):
            return str(there / p.relative_to(base))
    return value


def send(value, root, host):
    """Copy a file under ROOT to the host's data folder (the MLP files the seats read)."""
    if value and host.get("ssh") and Path(value).is_relative_to(root):
        there = remote_path(value, root, host)
        run(["ssh", host["ssh"], f"mkdir -p {shlex.quote(str(Path(there).parent))}"])
        run(["rsync", "-a", value, f"{host['ssh']}:{there}"])


def spread(n, hosts):
    """n games over the hosts in proportion to their parallel games: [(host, first index, count)]."""
    total = sum(h["par"] for h in hosts)
    out, start = [], 0
    for k, h in enumerate(hosts):
        c = n - start if k == len(hosts) - 1 else round(n * h["par"] / total)
        out.append((h, start, c))
        start += c
    return out


def games(root, cfg, out_rel, n, first, arms, env, iters):
    """n paired games (paired_arms.sh) over the hosts, ITERS fixed, one core a game; the .json files collected here.
    With "queue" in the config, queued instead for the workers of jobs.py's server (any machine, the next free core)."""
    if cfg.get("queue"):
        import jobs
        jobs.enqueue(root, out_rel, first, n, arms, env, iters)
        return jobs.wait(root, out_rel, first, n, stop=lambda: halted(root))
    procs = []
    for host, start, count in spread(n, cfg["hosts"]):
        if count <= 0:
            continue
        out = data_of(host, root) / out_rel
        for v in env.values():
            send(v, root, host)
        vars_ = {"CODE": host["code"], "PY": host["python"], "OUT": str(out), "FIRST": str(first + start),
                 "COUNT": str(count), "PAR": str(host["par"]), "THREADS": "1", "NB_THREADS": "1", "ITERS": str(iters),
                 "TIMEOUT": "300", "CPUS": host["cpus"], "ARMS": arms,
                 **{k: remote_path(v, root, host) for k, v in env.items()}}
        script = f"{host['code']}/experiments/2026-11-20-root-prior/paired_arms.sh"
        if host.get("ssh"):
            exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in vars_.items())
            procs.append(subprocess.Popen(["ssh", host["ssh"], f"{exports} nice -n 5 bash {script}"]))
        else:
            procs.append(subprocess.Popen(["nice", "-n", "5", "bash", script], env={**os.environ, **vars_}))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("a games batch failed")
    local = root / out_rel
    local.mkdir(parents=True, exist_ok=True)
    for host, _, count in spread(n, cfg["hosts"]):
        if host.get("ssh") and count > 0:
            run(["rsync", "-a", f"{host['ssh']}:{data_of(host, root) / out_rel}/", f"{local}/"])
    return sorted(local.glob("seed_*.json"))


def interval(diffs):
    m = st.mean(diffs)
    if len(diffs) < 2:
        return m, float("nan"), float("nan")
    h = next((t for k, t in T975 if len(diffs) - 1 <= k), 1.96) * st.stdev(diffs) / math.sqrt(len(diffs))
    return m, m - h, m + h


def gained(files, arm="agent:play", base="agent:play_b"):
    """Per game: the base's mean place minus the candidate's (> 0 = the candidate finished ahead)."""
    out = []
    for f in files:
        d = json.load(open(f))
        names = [e.split(".")[-1] for e in d["lineup"]]
        for res in d["results"]:
            ranks = {}
            for name, r in zip(names, res):
                ranks.setdefault(name, []).append(r["rank"])
            out.append(st.mean(ranks[base]) - st.mean(ranks[arm]))
    return out


def generation(root, cfg, state):
    g = len(state["generations"]) + 1
    gen = root / f"gen_{g:03d}"
    gen.mkdir(parents=True, exist_ok=True)
    current = state["current"]
    seat_env = {"LOOP_MLP": current}
    log(root, f"generation {g}: teacher {current}")
    # 1 self-play
    first = cfg["first_seed"] + 10000 * g
    played = games(root, cfg, f"gen_{g:03d}/games", cfg["selfplay"], first, f"{SEAT}:play", seat_env, cfg["iters_play"])
    log(root, f"  games: {len(played)}")
    if halted(root):
        return
    # 2 labels (here; the shards are what training reads)
    shards = gen / "shards"
    run([sys.executable, str(HERE / "label.py"), current, str(shards), *map(str, played), "--per-game",
         str(cfg["per_game"]), "--iterations", str(cfg["iters_label"]), "--workers", str(cfg["hosts"][0]["par"])],
        env={"PYTHONPATH": str(REPO), "NUMBA_NUM_THREADS": "1"})
    shard_files = sorted(p for p in shards.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    log(root, f"  labels: {len(shard_files)} games")
    if halted(root):
        return
    # 3 features
    feat = gen / "feat"
    fv = Path(cfg["fovea_dir"])        # the working copy: its scoring imports the whole-board net's code beside it
    run([sys.executable, str(fv / "fovea.py"), str(feat), *map(str, shard_files)],
        env={"PYTHONPATH": str(REPO), "FOVEA_LAYOUT": "u4", "FOVEA_DRIFT": "10", "FOVEA_K": "8",
             "WORKERS": str(cfg["hosts"][0]["par"])})
    # 4 train: base games + every generation's labels, one features folder of links
    split, fdir = gen / "split", gen / "fdir"
    split.mkdir(exist_ok=True)
    fdir.mkdir(exist_ok=True)
    pool = Path(cfg["base_split"], "pool.txt").read_text().split()[:cfg["base_games"]]
    for p in Path(cfg["base_feat"]).glob("*.npz"):
        (fdir / p.name).unlink(missing_ok=True)
        (fdir / p.name).symlink_to(p)
    for k in range(1, g + 1):
        for p in sorted((root / f"gen_{k:03d}" / "shards").glob("*.npz")):
            if not p.name.endswith(".tmp.npz"):
                pool.append(str(p))
                f = root / f"gen_{k:03d}" / "feat" / p.name
                (fdir / p.name).unlink(missing_ok=True)
                (fdir / p.name).symlink_to(f)
    (split / "pool.txt").write_text("\n".join(pool) + "\n")
    (split / "val.txt").write_text(Path(cfg["base_split"], "val.txt").read_text())
    train = gen / "train"
    train.mkdir(exist_ok=True)
    for s in range(cfg["seeds"]):
        out = train / f"s{s}.json"
        if not out.exists():
            run([sys.executable, str(fv / "fovea_train.py"), str(out), "--games", str(len(pool)),
                 "--passes", str(cfg["passes"]), "--parts", "coarse", "heads", "--split", str(split), "--fdir",
                 str(fdir), "--target", "value", "--tau", "0.01", "--seed", str(s)],
                env={"PYTHONPATH": str(REPO), "FOVEA_LAYOUT": "u4", "FOVEA_K": "8", "NUMBA_NUM_THREADS": "1"})
    # 5 export the best seed by half A
    res = {p: json.load(open(p)) for p in sorted(train.glob("s[0-9]*.json"))}
    best = max(res, key=lambda p: res[p]["best_A"])
    cand = gen / "mlp.npz"
    sys.path[:0] = [str(REPO)]
    from agents.mcts import fovea_root
    fovea_root.export(str(best.with_suffix(".pt")), str(cand))
    log(root, "  trained: " + ", ".join(f"{p.stem} A {r['best_A']:.3f} B {r['B']}" for p, r in res.items())
        + f" -> {best.stem}")
    # 5b the learned leaf's offline gate: one more seed whose value head learns the search's root value, scored
    # against territory on the base's held-out games (value_gate.py); a PASS is logged for a person to take to games
    # with the position after each explored move as extra rows (children.py): the base games' are built once
    # (base_children, its shards and features folders), this generation's here
    vrun = train / "value_s0.json"
    if not vrun.exists():
        run([sys.executable, str(HERE / "children.py"), str(gen / "child_shards"), str(gen / "child_feat"),
             *map(str, shard_files), "--workers", str(cfg["hosts"][0]["par"])],
            env={"PYTHONPATH": str(REPO), "FOVEA_LAYOUT": "u4", "NUMBA_NUM_THREADS": "1"})
        vsplit = gen / "split_value"
        vsplit.mkdir(exist_ok=True)
        kids = []
        for k in range(1, g + 1):
            kids += sorted((root / f"gen_{k:03d}" / "child_shards").glob("child_*.npz"))
        base = Path(cfg["base_children"])
        kids += sorted((base / "child_shards").glob("child_*.npz"))[:cfg["base_children_games"]]   # the 6 GB GPU
        for p in [*(base / "child_feat").glob("child_*.npz")] + [
                f for k in range(1, g + 1) for f in (root / f"gen_{k:03d}" / "child_feat").glob("child_*.npz")]:
            (fdir / p.name).unlink(missing_ok=True)
            (fdir / p.name).symlink_to(p)
        kids = [str(p) for p in kids if not p.name.endswith(".tmp.npz")]
        (vsplit / "pool.txt").write_text("\n".join(pool + kids) + "\n")
        (vsplit / "val.txt").write_text((split / "val.txt").read_text())
        run([sys.executable, str(fv / "fovea_train.py"), str(vrun), "--games", str(len(pool) + len(kids)),
             "--passes", str(cfg["passes"]), "--parts", "coarse", "heads", "--split", str(vsplit), "--fdir",
             str(fdir), "--target", "value", "--tau", "0.01", "--value-target", "search", "--seed", "0"],
            env={"PYTHONPATH": str(REPO), "FOVEA_LAYOUT": "u4", "FOVEA_K": "8", "NUMBA_NUM_THREADS": "1"})
    held = Path(cfg["base_split"], "val.txt").read_text().split()
    vg = subprocess.run([sys.executable, str(HERE / "value_gate.py"), str(vrun.with_suffix(".pt")), *held,
                         "--positions", "200000", "--gap", "0.08", "--min-visits", "50"],
                        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)})
    value_report = [x for x in vg.stdout.splitlines() if x.strip()]
    (gen / "value_gate.txt").write_text(vg.stdout + vg.stderr[-2000:])
    log(root, "  value gate: " + " | ".join(value_report[-3:]))
    if halted(root):
        return
    # 6 gate
    gate_env = {"LOOP_MLP": str(cand), "LOOP_MLP_B": current}
    files = games(root, cfg, f"gen_{g:03d}/gate", cfg["gate"], first + 5000, f"{SEAT}:play {SEAT}:play_b",
                  gate_env, cfg["iters_gate"])
    # 7 decide
    m, lo, hi = interval(gained(files))
    promote = m > 0
    entry = {"generation": g, "teacher": current, "candidate": str(cand), "gate_games": len(files),
             "gained": [m, lo, hi], "promoted": promote, "submission_candidate": promote and lo > 0,
             "train": {p.stem: {"A": r["best_A"], "B": r["B"]} for p, r in res.items()},
             "value_gate": value_report[-3:], "leaf_candidate": any(x.startswith("PASS") for x in value_report)}
    state["generations"].append(entry)
    if promote:
        state["current"] = str(cand)
    (root / "state.json").write_text(json.dumps(state, indent=1))
    log(root, f"  gate: {len(files)} games, candidate {m:+.2f} [{lo:+.2f}, {hi:+.2f}] places -> "
              + ("PROMOTED" if promote else "kept the current MLP")
              + (" (submission candidate: confirm with 8 workers)" if entry["submission_candidate"] else ""))


def settings(root):
    """ROOT/loop.json over the defaults (written on the first call), read at the start of every generation: an edit
    takes effect at the next one, with no restart."""
    path = Path(root) / "loop.json"
    if not path.exists():
        path.write_text(json.dumps(DEFAULTS, indent=1))
    return {**DEFAULTS, **json.loads(path.read_text())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "lab-iacd-data" / "nodeloop"))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--generations", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    settings(root)
    if not state_path.exists():
        state_path.write_text(json.dumps({"current": str(REPO / "agents/mcts/weights/fovea_u4_drift.npz"),
                                          "generations": []}, indent=1))
    state = json.loads(state_path.read_text())
    if a.status:
        print(json.dumps(state, indent=1))
        return
    for _ in range(a.generations):
        if halted(root):
            log(root, "HALT")
            return
        generation(root, settings(root), state)


if __name__ == "__main__":
    main()
