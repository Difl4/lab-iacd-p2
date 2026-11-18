"""Watch a paired game in the window: its moves from the archive (data/games) as a tron.record file, then tron.gui.

    python experiments/2026-11-10-life-leaf/show.py 9910006            # a game of life-leaf/run1, by seed
    python experiments/2026-11-10-life-leaf/show.py 9910006 --no-open  # only write the file

Seats are named by variant as the archive stores them: "territory" (A, the default leaf), "life" (B), "greedy_space".
In the window: SPACE plays/pauses, LEFT/RIGHT one turn, UP/DOWN 10, PAGE UP/DOWN 100; the legend shows each
rider's territory.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tron import archive
from tron.record import FORMAT

HERE = Path(__file__).parent


def record_of(game):
    """A stored game as a tron.record dictionary. The engine ignores the moves of dead riders, which the archive
    keeps as forward."""
    return {"format": FORMAT, "players": game["seats"], "size": game["size"], "max_turns": 3000,
            "seed": game["seed"], "moves": ["".join("FLR"[m] for m in row) for row in game["moves"]],
            "finished": True, "ranking": None, "saved": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--source", default="life-leaf/run1")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    rows = archive.query(source=a.source, seed=a.seed)
    if not rows:
        sys.exit(f"no game with seed {a.seed} in {a.source}")
    game = archive.load(rows[0]["id"])
    for name, rank in zip(game["seats"], game["ranks"]):
        print(f"  {name:12s} rank {rank:4.1f}")
    out = HERE / "results" / "replays" / f"seed_{a.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record_of(game)))
    print(out)
    if not a.no_open:
        subprocess.run([sys.executable, "-m", "tron.gui", "--replay", str(out)], check=False)


if __name__ == "__main__":
    main()
