"""Correctness first (every implementation, every query, identical counts), then timing.

Per game phase, one round calls an implementation on every query of the phase; the implementations
take turns in a shuffled order each round, so a drift in clock speed spreads over all of them. Pure
Python runs on a fixed subsample of 25 queries per phase. Writes results/<host>.json (raw rounds,
machine, commit) and results/<host>.csv (medians).

    python boards.py               # results/queries.npz, from 10 seeded games
    taskset -c 4 env NUMBA_NUM_THREADS=1 python bench.py
"""

import csv
import ctypes
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numba  # noqa: E402

from kernels import (nbb_space, nbb_territory, nbt2_space, nbt2_territory, nbt_space,  # noqa: E402
                     nbt_territory, pack, pack_int, pyb_space)
from tron.optimized.features import nb_space, nb_territory  # noqa: E402
from tron.optimized._jit import njit  # noqa: E402
from tron.standard.features import space, territory  # noqa: E402

ROUNDS = int(os.environ.get("ROUNDS", "15"))
PY_SAMPLE = 25
BASELINE = "numba BFS, no modulo"


def load_rust():
    so = HERE / "rust/target/release/libtronbb.so"
    if not so.exists():
        return None
    lib = ctypes.CDLL(str(so))
    P = ctypes.c_void_p
    for name in ("rs_space_bfs", "rs_space_bb"):
        getattr(lib, name).argtypes = [P, ctypes.c_int32, ctypes.c_int32]
        getattr(lib, name).restype = ctypes.c_int64
    lib.rs_noop.argtypes = [P, ctypes.c_int32, ctypes.c_int32]
    lib.rs_noop.restype = ctypes.c_int64
    for name in ("rs_territory_bfs", "rs_territory_bb"):
        getattr(lib, name).argtypes = [P, P, P, ctypes.c_int32, P]
        getattr(lib, name).restype = None
    return lib


@njit
def noop(board, r, c):
    return 0


def call_overhead(rust, board):
    """Median cost of one empty call from Python, in microseconds: what every row above includes."""
    calls = {"numba": (noop, (board, 1, 2))}
    if rust:
        calls["ctypes"] = (rust.rs_noop, (ptr(board), 1, 2))
    out = {}
    for name, (fn, args) in calls.items():
        fn(*args)
        out[name] = float(np.median([timed([args] * 100000, fn) for _ in range(ROUNDS)]))
    return out


def ptr(a):
    return a.ctypes.data


def rs_territory(fn, out):
    def call(b, h, a):
        fn(ptr(b), ptr(h), ptr(a), len(a), ptr(out))
        return out.copy()
    return call


def implementations(data, t, kind, rust):
    """[(label, argument tuples, function)]: the first is the reference every other must equal."""
    B, RC, H, A = data[f"b{t}"], data[f"rc{t}"], data[f"h{t}"], data[f"a{t}"]
    n = len(B)
    sub = np.random.default_rng(t).choice(n, size=min(PY_SAMPLE, n), replace=False)
    packed = [pack(b) for b in B]
    if kind == "space":
        ints = [pack_int(b) for b in B]
        q = [(int(RC[i, 0]), int(RC[i, 1])) for i in range(n)]
        impls = [("numba BFS (current)", [(B[i], *q[i]) for i in range(n)], nb_space),
                 ("numba BFS, no modulo", [(B[i], *q[i]) for i in range(n)], nbt_space),
                 ("numba bitboard, all rows", [(packed[i], *q[i]) for i in range(n)], nbb_space),
                 ("numba bitboard, frontier rows", [(packed[i], *q[i]) for i in range(n)], nbt2_space),
                 ("python BFS (current fallback)", [(B[i], *q[i]) for i in sub], space),
                 ("python big-int bitboard", [(ints[i], *q[i]) for i in sub], pyb_space)]
        if rust:
            impls += [("rust BFS", [(ptr(B[i]), *q[i]) for i in range(n)], rust.rs_space_bfs),
                      ("rust bitboard", [(ptr(packed[i]), *q[i]) for i in range(n)], rust.rs_space_bb)]
    else:
        H = [np.ascontiguousarray(h) for h in H]
        A = [np.ascontiguousarray(a) for a in A]
        impls = [("numba BFS (current)", [(B[i], H[i], A[i]) for i in range(n)], nb_territory),
                 ("numba BFS, no modulo", [(B[i], H[i], A[i]) for i in range(n)], nbt_territory),
                 ("numba bitboard, all rows", [(packed[i], H[i], A[i]) for i in range(n)], nbb_territory),
                 ("numba bitboard, frontier rows", [(packed[i], H[i], A[i]) for i in range(n)], nbt2_territory),
                 ("python BFS (current fallback)", [(B[i], H[i], A[i]) for i in sub], territory)]
        if rust:
            out = np.zeros(len(A[0]), np.int32)
            impls += [("rust BFS", [(B[i], H[i], A[i]) for i in range(n)],
                       rs_territory(rust.rs_territory_bfs, out)),
                      ("rust bitboard", [(packed[i], H[i], A[i]) for i in range(n)],
                       rs_territory(rust.rs_territory_bb, out))]
    index = {label: (sub if len(args) == len(sub) and len(sub) < n else range(n)) for label, args, _ in impls}
    return impls, index, n


def check(kind, impls, index, n):
    norm = (lambda x: int(x)) if kind == "space" else (lambda x: [int(v) for v in x])
    ref = [norm(impls[0][2](*args)) for args in impls[0][1]]
    for label, argss, fn in impls[1:]:
        for j, args in zip(index[label], argss):
            got = norm(fn(*args))
            assert got == ref[j], (kind, label, j, got, ref[j])
    return n


def timed(argss, fn):
    t0 = time.perf_counter_ns()
    for args in argss:
        fn(*args)
    return (time.perf_counter_ns() - t0) / len(argss) / 1e3


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return None


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def machine():
    cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
               platform.processor())
    affinity = sorted(os.sched_getaffinity(0))
    return {"host": socket.gethostname(), "cpu": cpu, "affinity": affinity,
            "governor": read(f"/sys/devices/system/cpu/cpu{affinity[0]}/cpufreq/scaling_governor"),
            "platform_profile": read("/sys/firmware/acpi/platform_profile"),
            "python": sys.version.split()[0], "numpy": np.__version__, "numba": numba.__version__,
            "rustc": sh("rustc", "--version") or sh(str(Path.home() / ".cargo/bin/rustc"), "--version"),
            "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
            "commit": sh("git", "rev-parse", "HEAD"), "dirty": bool(sh("git", "status", "--porcelain"))}


def main():
    data = np.load(HERE / "results/queries.npz")
    phases = sorted(int(k[1:]) for k in data if k.startswith("b"))
    rust = load_rust()
    rng = np.random.default_rng(0)
    info = machine()
    print(json.dumps(info))
    B = data[f"b{phases[0]}"]
    results = {"machine": info, "rounds": ROUNDS, "pack_us": {
        "uint64 rows": float(np.median([timed([(b,) for b in B], pack) for _ in range(ROUNDS)])),
        "python int": float(np.median([timed([(b,) for b in B], pack_int) for _ in range(ROUNDS)]))},
        "call_overhead_us": call_overhead(rust, np.ascontiguousarray(B[0])), "kernels": []}
    print("pack per board (us):", results["pack_us"])
    print("empty call (us):", results["call_overhead_us"])
    for kind in ("space", "territory"):
        print(f"\n## {kind}: median us per call [IQR] over {ROUNDS} rounds; speed vs '{BASELINE}'")
        for t in phases:
            impls, index, n = implementations(data, t, kind, rust)
            check(kind, impls, index, n)
            for _, argss, fn in impls:                 # compile outside the timing
                fn(*argss[0])
            times = {label: [] for label, _, _ in impls}
            for _ in range(ROUNDS):
                for k in rng.permutation(len(impls)):
                    label, argss, fn = impls[k]
                    times[label].append(timed(argss, fn))
            fill = float(data[f"b{t}"].mean())
            print(f"turn {t:4d} (board {fill:.0%} full, {n} queries, all identical):")
            base = np.median(times[BASELINE])
            for label, v in times.items():
                q1, m, q3 = np.percentile(v, [25, 50, 75])
                print(f"    {label:32s} {m:9.1f} [{q1:8.1f}, {q3:8.1f}]   x{base / m:6.2f}")
                results["kernels"].append({"kernel": kind, "turn": t, "fill": fill, "impl": label,
                                           "queries": len(index[label]), "median_us": m, "q1_us": q1,
                                           "q3_us": q3, "speed_vs_baseline": base / m, "rounds_us": v})
    out = HERE / "results" / info["host"]
    out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "turn", "fill", "impl", "queries", "median_us", "q1_us", "q3_us", "speed_vs_baseline"])
        for r in results["kernels"]:
            w.writerow([r["kernel"], r["turn"], f"{r['fill']:.3f}", r["impl"], r["queries"],
                        f"{r['median_us']:.2f}", f"{r['q1_us']:.2f}", f"{r['q3_us']:.2f}",
                        f"{r['speed_vs_baseline']:.3f}"])
    print(f"\nwrote {out.with_suffix('.json')} and .csv")


if __name__ == "__main__":
    main()
