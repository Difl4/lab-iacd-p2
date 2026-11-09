"""Per-move time summary of paired evaluations (tron.evaluate --out files), the one thing the game archive does not keep.

    python data/timings.py OUT.json FILE...     # FILE: seed_*.json or .json.gz

OUT: {seed: [[moves, moves over 1 s, slowest move in s], ...one per seat]}; merged into OUT if it exists.
"""
import gzip
import json
import sys
from pathlib import Path


def main():
    out = Path(sys.argv[1])
    table = json.loads(out.read_text()) if out.exists() else {}
    for f in sys.argv[2:]:
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            g = json.load(fh)
        for seed, res in zip(g["seeds"], g["results"]):
            table[str(seed)] = [[len(r["times"]), sum(t > 1.0 for t in r["times"]), round(max(r["times"], default=0.0), 4)] for r in res]
    out.write_text(json.dumps(dict(sorted(table.items())), separators=(",", ":")))
    print(f"{out}: {len(table)} games")


if __name__ == "__main__":
    main()
