"""Cells filled before a training game starts: tighter spaces and traps without changing the rules.

A filled cell is a trail like any other, so the engine's rules and the net's inputs stay as they are; only the
generated games (generate.py --obstacles) use them, never play(). Drawn from the game's seed and kept CLEAR cells
(in every direction) away from each start, so no rider starts boxed in:

    none            the empty torus, the tournament's board
    rooms:g:d       closed borders: full walls cut the torus into g x g rooms, several riders in each, with d doors
                    (gaps of 2-4 cells) in every wall between two rooms; d = 0 closed, more doors more open
    ring            rooms:1:0, the extreme: one room the size of the board
    walls[:k]       k straight segments (default 24) of 8 to 32 cells, across or down
    built:m         walls drawn as trails, new every seed: builder riders (mostly straight, turning at random,
                    never into a trail or a start's clear zone; a stuck one is replaced) drive on the empty board,
                    then leave; m = open (BUILT["open"] of the board filled) or almost (BUILT["almost"]: corridors
                    and bottlenecks), neither ever shutting a rider in, or closed (until CLOSED_SHARE of the riders
                    are shut in a region with company, at most BUILT["closed"] filled)
    trails          a real position's trails: a stored game (from `library`, generate.py's files) at 15-50% of its
                    length, shifted, rotated and flipped at random; drawn as trails:SEED:TURN, the game it came from
    mix             one of MIX per game, drawn from the seed (the variety of closed, almost closed and open); with a
                    library, real trails take as many draws as the built ones

Built and real trails must be acceptable(): every start keeps a region of MIN_ROOM cells (or an eighth of a small
board) and no rider is shut in alone (it could only fill: nothing to learn). A layout that fails is drawn again, up
to TRIES times; real trails then step back to an earlier turn of the source game (layout()). The layout a game
records is the one it played, and obstacles() rebuilds it exactly. ring and rooms (straight walls, the few same
pictures in every window) are kept for measuring, not drawn by mix.
"""

from pathlib import Path

import numpy as np

from agents.mcts.train.board import replay
from tron.encoding import DC, DR
from tron.optimized.fill import nb_region

CLEAR = 2
WALLS = 24
MIN_ROOM = 200
TRIES = 20
BUILT = {"open": 0.08, "almost": 0.18, "closed": 0.45}   # share of the board filled (closed: at most)
CLOSED_SHARE = 0.5
CHUNK = 64      # builder cells between checks
UNDO = 200      # chunks undone before a build stops where it is
MIX = ("none", "walls:24", "walls:48", "built:open", "built:almost", "built:closed", "built:closed")


def choose(spec, seed, library=None):
    """The layout a game plays: `spec`, the one its seed picks for "mix", and for "trails" which game and turn."""
    rng = np.random.default_rng([seed, 0x313])
    if spec == "mix":
        kinds = MIX + ("trails",) * sum(k.startswith("built") for k in MIX) if library else MIX
        spec = kinds[int(rng.integers(len(kinds)))]
    if spec != "trails":
        return spec
    files = sorted(Path(library).glob("seed_*.npz")) if library else []
    if not files:
        raise ValueError("trails need a folder of stored games (generate.py --obstacle-games)")
    path = files[int(rng.integers(len(files)))]
    with np.load(path) as d:
        T = len(d["moves"])
    return f"trails:{int(path.stem.split('_')[1])}:{int(rng.integers(int(0.15 * T), max(int(0.5 * T), int(0.15 * T) + 1)))}"


def layout(spec, seed, size, heads, library=None):
    """(the layout played, its obstacles): choose(spec, seed, library), with real trails stepped back until every
    start has room."""
    spec = choose(spec, seed, library)
    while True:
        try:
            return spec, obstacles(spec, seed, size, heads, library)
        except Boxed:
            _, source, turn = spec.split(":")
            spec = f"trails:{source}:{int(turn) * 3 // 4}"


class Boxed(ValueError):
    """No placement of these trails leaves every start room."""


def obstacles(spec, seed, size, heads, library=None):
    """(size, size) uint8: 1 where the cell starts filled, for the layout choose(spec, seed, library)."""
    spec = choose(spec, seed, library)
    kind, _, rest = spec.partition(":")
    mask = np.zeros((size, size), np.uint8)
    if kind == "none":
        return mask
    if kind not in ("ring", "rooms", "walls", "trails", "built"):
        raise ValueError(f"unknown obstacles {spec!r}: none, ring, rooms:g:d, walls[:k], built:m, trails or mix")
    rng = np.random.default_rng([seed, 0x0B57AC1E])
    near = np.zeros((size, size), np.bool_)
    for r, c in heads:
        rows = [(r + d) % size for d in range(-CLEAR, CLEAR + 1)]
        cols = [(c + d) % size for d in range(-CLEAR, CLEAR + 1)]
        near[np.ix_(rows, cols)] = True
    if kind == "trails":
        source, turn = (int(v) for v in rest.split(":"))
        board = _position(Path(library) / f"seed_{source:06d}.npz", source, turn, size)
        rng = np.random.default_rng([seed, 0x0B57AC1E, turn])
        for _ in range(TRIES):
            moved = np.rot90(board[:, ::-1] if rng.integers(2) else board, int(rng.integers(4)))
            mask = np.roll(moved, tuple(int(v) for v in rng.integers(size, size=2)), (0, 1)).astype(np.uint8)
            mask[near] = 0
            if acceptable(mask, heads):
                return mask
        raise Boxed(f"{spec}: no placement in {TRIES} leaves every start {MIN_ROOM} cells")
    if kind == "built":
        if rest not in BUILT:
            raise ValueError(f"built:{rest}: open, almost or closed")
        return _build(rest, size, near, heads, rng)
    if kind == "walls":
        for _ in range(int(rest) if rest else WALLS):
            length = int(rng.integers(8, 33))
            r, c = (int(v) for v in rng.integers(size, size=2))
            if rng.integers(2):
                mask[r, [(c + k) % size for k in range(length)]] = 1
            else:
                mask[[(r + k) % size for k in range(length)], c] = 1
        mask[near] = 0
        return mask
    grid, doors = (1, 0) if kind == "ring" else (int(v) for v in rest.split(":"))
    rows = _lines(~near.any(axis=1), grid, size, rng)
    cols = _lines(~near.any(axis=0), grid, size, rng)
    mask[rows, :] = 1
    mask[:, cols] = 1
    for line, across, cuts in [(r, True, cols) for r in rows] + [(c, False, rows) for c in cols]:
        for a, b in zip(cuts, [*cuts[1:], cuts[0] + size]):          # the wall between two crossings
            for k in range(doors):                                   # one door in each of `doors` equal parts
                lo, hi = a + 2 + (b - a - 3) * k // doors, a + 2 + (b - a - 3) * (k + 1) // doors
                width = min(int(rng.integers(2, 5)), hi - lo)
                start = int(rng.integers(lo, hi - width + 1))
                cells = [(start + j) % size for j in range(width)]
                if across:
                    mask[line, cells] = 0
                else:
                    mask[cells, line] = 0
    return mask


def _position(path, seed, turn, size):
    """The trails of a stored game before `turn` (on the obstacles it started with)."""
    with np.load(path) as d:
        for t, board, *_ in replay(seed, d["moves"], size, d.get("obstacles")):
            if t == turn:
                return board.copy()
    raise ValueError(f"{path} has no turn {turn}")


def _regions(mask, heads):
    """Per rider: (its start region's cells, riders sharing it, closed: under 90% of the free board)."""
    board = mask.copy()
    for r, c in heads:
        board[int(r), int(c)] = 1
    free = int((board == 0).sum())
    regions = [nb_region(board, int(r), int(c)) for r, c in heads]
    return [(int(g.sum()), 1 + sum(bool((g & h).any()) for j, h in enumerate(regions) if j != i), g.sum() < 0.9 * free)
            for i, g in enumerate(regions)]


def acceptable(mask, heads):
    need = min(MIN_ROOM, mask.size // 8)
    return all(cells >= need and not (closed and riders == 1) for cells, riders, closed in _regions(mask, heads))


def _closed_share(mask, heads):
    rows = _regions(mask, heads)
    return sum(closed and riders >= 2 for _, riders, closed in rows) / len(rows)


def _build(mode, size, near, heads, rng):
    """Builder riders' trails on the empty board (see built:m), grown CHUNK cells at a time: a chunk that breaks
    the mode's rule (open, almost: nobody shut in; closed: acceptable()) is undone and its builder replaced."""
    mask = np.zeros((size, size), np.uint8)
    target = int(BUILT[mode] * size * size)
    kept, builder, undone = mask.copy(), None, 0
    while int(kept.sum()) < target and undone < UNDO:
        mask[:] = kept
        for _ in range(CHUNK):
            if builder is None:
                r, c = (int(v) for v in rng.integers(size, size=2))
                if mask[r, c] or near[r, c]:
                    continue
                builder = (r, c, int(rng.integers(4)))
                mask[r, c] = 1
                continue
            r, c, h = builder
            turns = (0, -1, 1) if rng.random() < 0.9 else ((-1, 1, 0) if rng.random() < 0.5 else (1, -1, 0))
            builder = None
            for t in turns:
                hh = (h + t) % 4
                rr, cc = (r + int(DR[hh])) % size, (c + int(DC[hh])) % size
                if not mask[rr, cc] and not near[rr, cc]:
                    builder = (rr, cc, hh)
                    mask[rr, cc] = 1
                    break
        rows = _regions(mask, heads)
        ok = acceptable(mask, heads) if mode == "closed" else not any(closed for _, _, closed in rows)
        if not ok:
            builder, undone = None, undone + 1
            continue
        kept = mask.copy()
        if mode == "closed" and _closed_share(kept, heads) >= CLOSED_SHARE:
            break
    return kept


def _lines(clear, grid, size, rng):
    """`grid` rows (or columns) clear of every start, spread evenly from a random offset: sorted indices."""
    free = np.flatnonzero(clear)
    if not len(free):
        raise ValueError(f"no line {CLEAR} cells clear of every start on a {size}-cell board")
    offset = int(rng.integers(size))
    picked = []
    for k in range(grid):
        want = (offset + k * size // grid) % size
        gap = np.minimum(np.abs(free - want), size - np.abs(free - want))
        picked.append(int(free[np.argmin(gap)]))
    if len(set(picked)) < grid:
        raise ValueError(f"cannot fit {grid} walls between the starts on a {size}-cell board")
    return sorted(picked)
