"""Evolution of the weighted leaf's cell weights by play (2 Dec, Tiago: learn what a cell is worth from game results,
with exploration, at full size; use the latest weights only once they have shown they learned something).

Each round: K random directions e_k (one per pair); pair k plays one full field game (field_seats:weighted, our seat
charged 0.44 of the iterations) with weights theta + sigma * e_k and one with theta - sigma * e_k, on the same seed (the
same lineup and start), and scores d_k = place(minus) - place(plus): positive when the plus side did better. The
weights move along sum_k d_k e_k (normalised by the round's spread of d). Every round also tests whether the weights
matter at all: the regression of every d so far on its e (no intercept), Wald statistic W against chi-square with
P degrees of freedom; p large = no detectable slope (the moves are noise). State in OUT/state.json, games in OUT/r*/.
usage: es_driver.py OUT [--k 8] [--rounds 200]   (env: CODE, PY, CORES = the cores for games, FRACTION 0.25)
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
START = np.array([0.0, 0.0, 1.0, 0.0])                  # agents.mcts.cell_weights.START: the territory leaf
SIGMA = np.array([0.15, 0.30, 0.50, 0.50])              # nudge sizes: alpha0, alpha1, log beta, kappa x 100
LOW, HIGH = np.array([-0.5, -1.0, -3.0, -1.0]), np.array([1.0, 2.0, 4.0, 5.0])
SEED_BASE = 9_960_000


def chi2_sf(w, p):
    """P(chi2_p > w) for even p (closed form)."""
    term, s = 1.0, 1.0
    for i in range(1, p // 2):
        term *= (w / 2) / i
        s += term
    return math.exp(-w / 2) * s


def slope_test(E, d):
    """Wald test of d = E b + noise, b = 0: (statistic, p, b)."""
    E, d = np.asarray(E, float), np.asarray(d, float)
    n, p = E.shape
    if n <= p + 1:
        return float("nan"), float("nan"), [float("nan")] * p
    G = E.T @ E
    b = np.linalg.solve(G, E.T @ d)
    resid = d - E @ b
    s2 = resid @ resid / (n - p)
    w = float(b @ G @ b / s2)
    return w, chi2_sf(w, p), b.tolist()


def play_games(jobs, out, cores):
    """jobs: (name, seed, theta). Runs every job as one field game on a free core; returns {name: our place}."""
    env0 = {k: v for k, v in os.environ.items() if not k.startswith("MCTS_")}
    env0.update(MCTS_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", MCTS_TRAIL_DEVICE="cpu",
                FIELD_FRACTION=os.environ.get("FRACTION", "0.25"), FIELD_TMP=str(out / "tmp"),
                PYTHONPATH=f"{os.environ['CODE']}:{HERE}")
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    pending, running, places = list(jobs), {}, {}
    free = list(cores)
    while pending or running:
        while pending and free:
            name, seed, theta = pending.pop(0)
            done = out / name / f"seed_{seed}.json"           # finished before a restart: keep its result
            if done.exists():
                d = json.loads(done.read_text()); places[name] = d["results"][0][d["session"]["test_seat"]]["rank"]; continue
            core = free.pop(0)
            gdir = out / name; gdir.mkdir(exist_ok=True)
            env = dict(env0, MCTS_CELL_THETA=json.dumps([float(x) for x in theta]), ES_OPP_SEED=str(seed))   # same opponents in a pair
            cmd = ["nice", "-n", os.environ.get("NICE", "5"), "taskset", "-c", str(core), os.environ["PY"],
                   str(HERE / "session_field.py"), "--test", "field_seats:weighted", "--out", str(gdir),
                   "--first", str(seed), "--games", "1", "--max-turns", os.environ.get("MAXT", "2000")]
            log = open(gdir / "session.txt", "w")
            running[subprocess.Popen(cmd, cwd=os.environ["CODE"], env=env, stdout=log, stderr=subprocess.STDOUT)] = (name, seed, core, log)
        time.sleep(20)
        for proc in [p for p in running if p.poll() is not None]:
            name, seed, core, log = running.pop(proc); log.close(); free.append(core)
            f = out / name / f"seed_{seed}.json"
            if proc.returncode != 0 or not f.exists():
                raise SystemExit(f"game {name} seed {seed} failed (exit {proc.returncode}): see {out / name / 'session.txt'}")
            d = json.loads(f.read_text())
            places[name] = d["results"][0][d["session"]["test_seat"]]["rank"]
    return places


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=200); ap.add_argument("--lr", type=float, default=0.5)
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    state_f = out / "state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else dict(theta=START.tolist(), round=0, E=[], d=[], history=[])
    cores = [int(c) for c in os.environ["CORES"].split()]
    rng = np.random.default_rng(12345)
    for _ in range(st["round"]):                         # the same directions after a restart
        rng.standard_normal((a.k, len(START)))
    while st["round"] < a.rounds:
        r = st["round"]; theta = np.array(st["theta"])
        eps = rng.standard_normal((a.k, len(START)))
        jobs = []
        for k in range(a.k):
            seed = SEED_BASE + r * a.k + k
            jobs.append((f"r{r:03d}_k{k}_plus", seed, np.clip(theta + SIGMA * eps[k], LOW, HIGH)))
            jobs.append((f"r{r:03d}_k{k}_minus", seed, np.clip(theta - SIGMA * eps[k], LOW, HIGH)))
        places = play_games(jobs, out, cores)
        d = np.array([places[f"r{r:03d}_k{k}_minus"] - places[f"r{r:03d}_k{k}_plus"] for k in range(a.k)])
        spread = d.std() if d.std() > 0 else 1.0
        step = a.lr * SIGMA * (eps.T @ d) / (a.k * spread)
        theta = np.clip(theta + step, LOW, HIGH)
        st["E"] += eps.tolist(); st["d"] += d.tolist()
        w, p, b = slope_test(st["E"], st["d"])
        st["history"].append(dict(round=r, theta=theta.tolist(), d=d.tolist(), wald=w, p=p, slope=b,
                                  mean_place_plus=float(np.mean([places[f"r{r:03d}_k{k}_plus"] for k in range(a.k)])),
                                  mean_place_minus=float(np.mean([places[f"r{r:03d}_k{k}_minus"] for k in range(a.k)]))))
        st["theta"] = theta.tolist(); st["round"] = r + 1
        tmp = state_f.with_suffix(".tmp"); tmp.write_text(json.dumps(st)); tmp.replace(state_f)
        print(f"round {r}: d {d.tolist()} -> theta {np.round(theta, 3).tolist()}; slope test over {len(st['d'])} pairs: "
              f"W {w:.2f}, p {p:.3f}", flush=True)


if __name__ == "__main__":
    main()
