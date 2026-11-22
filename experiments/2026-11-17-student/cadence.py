"""The tournament's 8 cores (19 Nov): how fresh can the root CNN be, and what does it cost the search? Stored 128x128
positions played one after another at 1 s a move by main's MCTS with T trees, while (optionally) a background thread
runs the root CNN (contexts.py's run5, torch on one thread) in a loop on the current position. Reported: iterations
per move (one forest, summed over its trees), moves between two finished CNN runs, the slowest move.

    python cadence.py --trees 8 [--cnn] [--moves 120] [--device cpu|cuda] [--cpus 0-7]
--cpus pins the whole process (trees and the CNN's thread) to those CPUs, as on the tournament's 8 cores; --device
runs the CNN there (its thread still drives it from the pinned CPUs).
"""
import argparse
import glob
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]
H = os.path.expanduser("~/lab-iacd-data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=8)
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--moves", type=int, default=120)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cpus", default="", help="e.g. 0-7 or 0,2,4")
    ap.add_argument("--once", action="store_true", help="the CNN runs once per new position, not in a loop")
    ap.add_argument("--no-cudnn", action="store_true", help="the framework's own conv kernels (ROCm: MIOpen off)")
    a = ap.parse_args()
    if a.cpus:
        cpus = set()
        for part in a.cpus.split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        os.sched_setaffinity(0, cpus)
    os.environ["MCTS_THREADS"] = str(a.trees)
    os.environ["NUMBA_NUM_THREADS"] = str(a.trees)
    from agents.mcts import play as P
    from agents.mcts.optimized import ITERATIONS
    from tron.engine import DIRECTIONS
    from cutgate import position
    files = sorted(glob.glob(H + "/rootcnn/games/*.npz"))
    rng = np.random.default_rng(0)
    current = {"pos": None, "n": 0}
    done = []
    stop = threading.Event()
    if a.cnn:
        import torch
        import contexts as C
        torch.set_num_threads(1)
        torch.backends.cudnn.enabled = not a.no_cudnn
        model, feats = C.load(H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt", a.device)

        failed = []
        d0 = dict(np.load(files[0]))
        w0 = time.perf_counter()
        C.context_rows([position(d0, 20)], model, feats, a.device)      # warm-up (kernels compiled), as at import
        warm_s = time.perf_counter() - w0

        def loop():
            try:
                run()
            except BaseException as e:  # noqa: BLE001 - re-raised in the main thread: a dead CNN must fail the run
                failed.append(e)

        def run():
            seen = 0
            while not stop.is_set():
                p, n = current["pos"], current["n"]
                if p is None or (a.once and n == seen):
                    time.sleep(0.002); continue
                seen = n
                C.context_rows([p], model, feats, a.device)
                done.append(time.perf_counter())
        th = threading.Thread(target=loop, daemon=True)
        th.start()
    iters, times, starts = [], [], []
    while len(iters) < a.moves:
        d = dict(np.load(files[rng.integers(len(files))]))
        T_ = len(d["alive"]) - 1
        t = int(rng.integers(20, max(21, T_ // 2)))
        al = np.flatnonzero(d["alive"][t])
        if len(al) < 3:
            continue
        lg = d["laid"]
        board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
        pos = lambda j: (int(d["heads"][t, j, 0]), int(d["heads"][t, j, 1]), DIRECTIONS[int(d["heading"][t, j])])  # noqa: E731
        current["pos"] = position(d, t); current["n"] += 1
        P._reuse["tree"] = None
        s = time.perf_counter()
        P.play(board, pos(al[0]), [pos(j) for j in al[1:]])
        times.append(time.perf_counter() - s); starts.append(s)
        tree = P._reuse["tree"]
        if tree is not None:
            iters.append(int(tree[3][:, ITERATIONS].sum()))
    stop.set()
    if a.cnn and failed:
        raise RuntimeError("the CNN thread failed; no cadence measured") from failed[0]
    span = starts[-1] + times[-1] - starts[0]
    out = {"trees": a.trees, "cnn": a.cnn, "device": a.device, "cpus": a.cpus, "once": a.once, "moves": len(iters), "iterations_median": int(np.median(iters)),
           "move_s_max": round(max(times), 3), "move_s_median": round(float(np.median(times)), 3)}
    if a.cnn:
        runs = [x for x in done if starts[0] <= x <= starts[-1] + times[-1]]
        out["cnn_warmup_s"] = round(warm_s, 2)
        out["cnn_runs"] = len(runs)
        out["moves_per_cnn_run"] = round(len(iters) / max(1, len(runs)), 2)
        out["cnn_s_per_run"] = round(span / max(1, len(runs)), 3)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
