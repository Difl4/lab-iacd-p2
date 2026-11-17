"""One file per run with what the archive does not keep, per seat: turn sealed off, turns lived, slowest move,
incidents. Run it on the tron.evaluate --out files of a run before they are imported and removed.

    python experiments/2026-11-10-life-leaf/summarise.py RUN_DIR OUT.json
"""

import glob
import json
import sys
from pathlib import Path


def seat(entry, result):
    times = result["times"]
    incidents = result["incidents"]
    return {"seat": entry, "sealed": result["sealed"], "survived": result["survived"],
            "slowest_ms": round(1000 * max(times), 1) if times else 0.0, "moves": len(times),
            "incidents": sum(incidents.values()) if isinstance(incidents, dict) else len(incidents or [])}


def main(run_dir, out):
    games = {}
    for path in sorted(glob.glob(str(Path(run_dir) / "seed_*.json"))):
        saved = json.loads(Path(path).read_text())
        games[str(saved["seeds"][0])] = [seat(e, r) for e, r in zip(saved["lineup"], saved["results"][0])]
    Path(out).write_text(json.dumps(games, indent=0))
    print(f"{len(games)} games -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
