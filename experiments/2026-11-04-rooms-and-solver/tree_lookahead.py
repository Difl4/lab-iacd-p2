"""The depth-2 look-ahead scored with min(colour bound, room-tree bound) instead of the colour bound alone,
on every region up to MAX_CELLS. Adds "fill_tree" to results/<host>.json.

    python tree_lookahead.py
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

import lookahead  # noqa: E402
from tree_bound import usable_after  # noqa: E402

MAX_CELLS = 2000


def main():
    path = HERE / "results" / f"{socket.gethostname()}.json"
    data = json.loads(path.read_text())
    z = np.load(HERE / "results" / "regions.npz")
    lookahead.bound_after = usable_after            # the only change: how a leaf is scored
    for x in data["regions"]:
        if x["size"] > MAX_CELLS:
            continue
        t = time.perf_counter()
        x["fill_tree"] = len(lookahead.fill_lookahead(z["boards"][x["index"]], tuple(x["head"]), 2))
        x["fill_tree_ms_per_move"] = 1e3 * (time.perf_counter() - t) / max(x["fill_tree"], 1)
        print(f"{x['size']:5d} cells: colour-scored {x['fill_lookahead']:5d}, tree-scored {x['fill_tree']:5d}, "
              f"bound {x['bound']}, {x['fill_tree_ms_per_move']:.1f} ms/move", flush=True)
    path.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
