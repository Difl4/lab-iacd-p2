"""A played game as data: who sat where, the seed and every turn's moves, enough to rebuild any turn.

The window (tron/gui.py) saves one JSON file per game; anything else can load it, rebuild a turn with
replay(), and hand that position to an agent with observation_at().

    python -m tron.record FILE...     # who finished where, and each rider's space every 100 turns
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from tron.encoding import from_game
from tron.engine import TronGame
from tron.standard.features import territory

FORMAT = 1
CODES = {"forward": "F", "left": "L", "right": "R"}
MOVES = {code: move for move, code in CODES.items()}
DEAD, ILLEGAL = "-", "?"


def new_record(players, size, max_turns, seed):
    return {"format": FORMAT, "players": list(players), "size": size, "max_turns": max_turns, "seed": seed,
            "moves": [], "finished": False, "ranking": None, "saved": None}


def add_turn(record, moves, riders):
    """One turn's moves, a character per rider: F/L/R, ? for anything illegal, - for a rider not playing."""
    record["moves"].append("".join(CODES.get(moves[i], ILLEGAL) if i in moves else DEAD for i in range(riders)))


def finish(record, game):
    record["finished"] = game.over
    record["ranking"] = [[r.index, rank] for r, rank in game.ranking()] if game.over else None


def save(record, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if record["saved"] is None:
        record["saved"] = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{record['saved']}-seed{record['seed']}.json"
    path.write_text(json.dumps(record))
    return path


def load(path):
    return json.loads(Path(path).read_text())


def replay(record, turn=None):
    """The game rebuilt from its seed and moves, stopped after `turn` turns (default: all of them)."""
    game = TronGame(n_riders=len(record["players"]), size=record["size"], max_turns=record["max_turns"],
                    seed=record["seed"], names=[f"P{i + 1} {p}" for i, p in enumerate(record["players"])])
    for codes in record["moves"][:turn]:
        game.step({i: MOVES.get(c, c) for i, c in enumerate(codes) if c != DEAD})
    return game


def observation_at(record, turn, rider):
    """What play(board, position, opponent_heads) received for `rider` before turn `turn` was played."""
    return replay(record, turn).observation(rider)


def territories(game):
    """Per rider, the free cells it reaches before any other living rider (0 when dead)."""
    board, heads, _, alive, _ = from_game(game)
    return [int(c) for c in territory(board, heads, alive)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--every", type=int, default=100, help="turns between space samples")
    a = ap.parse_args()
    for path in a.files:
        rec = load(path)
        game = replay(rec)
        print(f"{path}: seed {rec['seed']}, {rec['size']}², {len(rec['moves'])} turns"
              + ("" if rec["finished"] else " (unfinished)"))
        for r, rank in game.ranking():
            end = "alive" if r.alive else f"out on turn {r.death_turn}"
            print(f"  #{rank:g}  {r.name}  {end}")
        print("  space (cells reached first) by turn:")
        print("  turn " + " ".join(f"{f'P{i + 1}':>6}" for i in range(len(rec["players"]))))
        for t in range(0, len(rec["moves"]) + 1, a.every):
            cells = territories(replay(rec, t))
            print(f"  {t:4d} " + " ".join(f"{c:6d}" for c in cells))


if __name__ == "__main__":
    main()
