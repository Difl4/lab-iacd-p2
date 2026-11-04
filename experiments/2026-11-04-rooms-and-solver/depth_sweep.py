"""How deep must the look-ahead be? Every region the depth-2 fill leaves short of the colour bound, filled
at depths 1-5 (and 6-8 for regions up to 600 cells), with the time per move. Writes
results/depth_sweep-<host>.json.

    python depth_sweep.py
"""

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from lookahead import fill_lookahead  # noqa: E402


def main():
    data = json.loads((HERE / "results" / f"{socket.gethostname()}.json").read_text())
    z = np.load(HERE / "results" / "regions.npz")
    hard = sorted((x for x in data["regions"] if x["fill_lookahead"] < x["bound"]), key=lambda x: x["size"])
    rows = []
    for x in hard:
        row = {"size": x["size"], "bound": x["bound"], "longest": x.get("longest"), "proven": x.get("proven"),
               "depths": {}}
        for depth in range(1, 9 if x["size"] <= 600 else 6):
            t = time.perf_counter()
            n = len(fill_lookahead(z["boards"][x["index"]], tuple(x["head"]), depth))
            ms = 1e3 * (time.perf_counter() - t) / max(n, 1)
            row["depths"][depth] = {"cells": n, "ms_per_move": round(ms, 2)}
            print(f"size {x['size']:5d} bound {x['bound']:5d} depth {depth}: {n:5d} ({n / x['bound']:.1%}) {ms:7.2f} ms/move",
                  flush=True)
        rows.append(row)
    (HERE / "results" / f"depth_sweep-{socket.gethostname()}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
