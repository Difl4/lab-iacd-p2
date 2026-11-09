"""Every stored game, findable: an index with one row per game, the game itself as a small file, and an id that is
the game.

A game's id is a hash of what defines it: the board size, each rider's start (row, column, heading), the cells filled
before the first turn, and every move. The same game stored twice (another folder, another file format) gets the
same id and one index row; two games on one seed with different moves get different ids. A rider's moves after its
death mean nothing, so they are zeroed first (canonical_moves).

    data/games/index.jsonl             one JSON object per game: id, source, seed, size, riders, turns, ranks, ...
    data/games/<source>/<id>.npz       moves (turns, riders) int8 0 F / 1 L / 2 R; starts (riders, 3) int16 row,
                                       column, heading 0 N / 1 E / 2 S / 3 W; obstacles packed bits, when any

    from tron import archive
    rows = archive.query(source="loop/gen_002", size=128)
    game = archive.load(rows[0]["id"])           # {"moves", "starts", "obstacles", "size", ...}

The root is TRON_ARCHIVE, else data/games in this repository, read at every call.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HEADINGS = ("north", "east", "south", "west")


def root():
    return Path(os.environ.get("TRON_ARCHIVE") or Path(__file__).resolve().parents[1] / "data" / "games")


def starts_from_seed(seed, riders, size):
    """(riders, 3) int16: the reference engine's start of each rider for `seed` (row, column, heading index)."""
    from tron.engine import TronGame
    game = TronGame(n_riders=riders, size=size, seed=seed)
    return np.array([[r.row, r.col, HEADINGS.index(r.direction)] for r in game.riders], np.int16)


def canonical_moves(moves, deaths):
    """The moves with every rider's moves from its death turn on set to 0 (`deaths[i]` = the turn it died on,
    counted from 1 like the engine's death_turn; < 0 or None = never)."""
    out = np.array(moves, np.int8, copy=True)
    for i, d in enumerate(deaths):
        if d is not None and d >= 0:
            out[d:, i] = 0
    return out


def game_id(size, starts, moves, obstacles=None):
    """16 hex characters identifying the game (see the module docstring)."""
    h = hashlib.sha256(b"tron-game/1")
    starts = np.asarray(starts, np.int16)
    moves = np.asarray(moves, np.int8)
    h.update(np.array([size, starts.shape[0], moves.shape[0]], np.int64).tobytes())
    h.update(np.ascontiguousarray(starts).tobytes())
    if obstacles is not None and np.asarray(obstacles).any():
        h.update(b"obstacles")
        h.update(np.packbits(np.asarray(obstacles, bool).ravel()).tobytes())
    h.update(np.ascontiguousarray(moves).tobytes())
    return h.hexdigest()[:16]


def _folder(source):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in source.replace("/", "__"))


def index():
    path = root() / "index.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_index(rows):
    path = root() / "index.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))
    tmp.replace(path)


def add(size, starts, moves, source, obstacles=None, rows=None, **fields):
    """Store a game (moves already canonical) and index it; returns its id. A game already stored keeps its row,
    and the new source is listed in the row's "also". `rows` lets a bulk import keep the index in memory (pass the
    list from index() and call save(rows) at the end); the fields are anything JSON: seed, ranks, nets, settings."""
    moves = np.asarray(moves, np.int8)
    starts = np.asarray(starts, np.int16)
    gid = game_id(size, starts, moves, obstacles)
    own = rows is None
    rows = index() if own else rows
    known = {r["id"]: r for r in rows}
    if gid in known:
        row = known[gid]
        if source != row["source"] and source not in row.setdefault("also", []):
            row["also"].append(source)
    else:
        rel = Path(_folder(source)) / f"{gid}.npz"
        path = root() / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"moves": moves, "starts": starts}
        if obstacles is not None and np.asarray(obstacles).any():
            data["obstacles"] = np.packbits(np.asarray(obstacles, bool).ravel())
        np.savez_compressed(path, **data)
        rows.append({"id": gid, "source": source, "size": int(size), "riders": int(starts.shape[0]),
                     "turns": int(moves.shape[0]), "file": str(rel), "also": [], **fields})
    if own:
        _write_index(rows)
    return gid


def save(rows):
    _write_index(rows)


def query(rows=None, **filters):
    """The index rows whose fields equal every filter, e.g. query(source="loop/gen_002", size=64)."""
    return [r for r in (index() if rows is None else rows) if all(r.get(k) == v for k, v in filters.items())]


def load(gid):
    """The stored game: its index row plus moves, starts and obstacles (a (size, size) bool array or None)."""
    row = next((r for r in index() if r["id"] == gid), None)
    if row is None:
        raise KeyError(gid)
    with np.load(root() / row["file"]) as d:
        out = {**row, "moves": d["moves"].copy(), "starts": d["starts"].copy(), "obstacles": None}
        if "obstacles" in d.files:
            n = row["size"]
            out["obstacles"] = np.unpackbits(d["obstacles"])[: n * n].reshape(n, n).astype(bool)
    return out
