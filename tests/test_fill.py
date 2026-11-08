"""The endgame fill (`tron.standard.fill` and its twin): isolation, the usable-space bound, the fill move.

Each check runs on both twins (`IMPLS`), as in tests/test_twins.py.
"""

import numpy as np
import pytest

from tron.encoding import DC, DR, TURN
from tron.standard import fill as s_fill

IMPLS = {"standard": {"isolated": s_fill.isolated, "usable": s_fill.usable, "fill_move": s_fill.fill_move}}
try:
    from tron.optimized import fill as o_fill
    IMPLS["optimized"] = {"isolated": o_fill.nb_isolated, "usable": o_fill.nb_usable,
                          "fill_move": o_fill.nb_fill_move}
except ImportError:
    pass


def carve(n, cells):
    """A board of trails with `cells` free."""
    board = np.ones((n, n), np.uint8)
    for r, c in cells:
        board[r, c] = 0
    return board


def longest(board, r, c):
    """Exact longest walk from a head at (r, c) into free cells, by exhaustive search (tiny regions only)."""
    n = board.shape[0]
    best = 0
    for k in range(4):
        nr, nc = (r + DR[k]) % n, (c + DC[k]) % n
        if board[nr, nc] == 0:
            board[nr, nc] = 1
            best = max(best, 1 + longest(board, nr, nc))
            board[nr, nc] = 0
    return best


def colour_ub(board, r, c):
    from collections import deque
    n = board.shape[0]
    seen = np.zeros_like(board, bool)
    seen[r, c] = True
    q, cells = deque([(r, c)]), []
    while q:
        a, b = q.popleft()
        for k in range(4):
            na, nb = (a + DR[k]) % n, (b + DC[k]) % n
            if not seen[na, nb] and board[na, nb] == 0:
                seen[na, nb] = True
                cells.append((na, nb))
                q.append((na, nb))
    even = sum((a + b) % 2 == 0 for a, b in cells)
    return min(len(cells), 2 * min(even, len(cells) - even) + 1)


def small_regions(count, seed):
    """A head inside a random blob of at most ~14 free cells on an 8 x 8 board."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        board = (rng.random((8, 8)) < 0.45).astype(np.uint8)
        r, c = (int(x) for x in rng.integers(0, 8, 2))
        board[r, c] = 1
        if colour_ub(board, r, c) <= 14:
            out.append((board, r, c))
    return out


# A corridor from the head that ends at a cut cell, with a room on each side of it: a path can enter
# only one room, so the usable bound is far below the colour bound of all the cells.
#
#   . . . # . . .        rows 0-2: room A (cols 1-3) and room B (cols 5-7), joined through X = (2, 4)
#   . . . # . . .
#   . . . X . . .        the corridor runs down from (3, 4) to the head at (6, 4), touching no room
#   # # # | # # #
ROOMS = [(i, j) for i in (0, 1, 2) for j in (1, 2, 3)] + [(i, j) for i in (0, 1, 2) for j in (5, 6, 7)] \
    + [(2, 4), (3, 4), (4, 4), (5, 4)]
ROOMS_HEAD = (6, 4)


@pytest.mark.parametrize("impl", IMPLS)
def test_usable_never_below_the_longest_path(impl):
    usable = IMPLS[impl]["usable"]
    for board, r, c in small_regions(300, seed=7):
        assert usable(board, r, c) >= longest(board.copy(), r, c)


@pytest.mark.parametrize("impl", IMPLS)
def test_usable_counts_one_room_behind_a_cut_cell(impl):
    board = carve(12, ROOMS)
    r, c = ROOMS_HEAD
    exact = longest(board.copy(), r, c)
    got = IMPLS[impl]["usable"](board, r, c)
    assert exact <= got < colour_ub(board, r, c)
    assert got == exact == 4 + 9    # the corridor and the cut cell, then one 3 x 3 room


@pytest.mark.parametrize("impl", IMPLS)
def test_isolated(impl):
    isolated = IMPLS[impl]["isolated"]
    board = carve(12, ROOMS)
    heads = np.array([ROOMS_HEAD, (9, 9)], np.int32)
    alive = np.array([True, True])
    assert isolated(board, heads, alive, 0)                 # the opponent sits in solid trail, far away
    board[9, 9] = 1
    board[9, 10] = 0
    board[8, 10] = 0
    assert isolated(board, heads, alive, 0)                 # it has room, but not ours
    open_board = np.zeros((12, 12), np.uint8)
    open_board[6, 4] = open_board[9, 9] = 1
    assert not isolated(open_board, heads, alive, 0)
    assert isolated(open_board, heads, np.array([True, False]), 0)    # a dead opponent reaches nothing


def test_twins_agree():
    if "optimized" not in IMPLS:
        pytest.skip("numba missing")
    rng = np.random.default_rng(8)
    for _ in range(300):
        n = int(rng.choice([8, 12, 16]))
        board = (rng.random((n, n)) < rng.uniform(0.2, 0.6)).astype(np.uint8)
        heads = rng.integers(0, n, (3, 2)).astype(np.int32)
        for r, c in heads:
            board[r, c] = 1
        heading = rng.integers(0, 4, 3).astype(np.int8)
        alive = np.array([True, bool(rng.random() < 0.7), bool(rng.random() < 0.7)])
        r, c = heads[0]
        for name in ("usable",):
            assert IMPLS["standard"][name](board, r, c) == IMPLS["optimized"][name](board, r, c)
        assert IMPLS["standard"]["isolated"](board, heads, alive, 0) == IMPLS["optimized"]["isolated"](board, heads, alive, 0)
        assert IMPLS["standard"]["fill_move"](board, heads, heading, 0) == IMPLS["optimized"]["fill_move"](board, heads, heading, 0)


def walk(board, heads, heading, chooser):
    """Cells filled by playing `chooser` alone until it crashes."""
    board, heads, heading = board.copy(), heads.copy(), heading.copy()
    n, filled = board.shape[0], 0
    while True:
        h = (heading[0] + TURN[chooser(board, heads, heading)]) % 4
        r, c = (heads[0, 0] + DR[h]) % n, (heads[0, 1] + DC[h]) % n
        if board[r, c]:
            return filled
        board[r, c] = 1
        heads[0] = (r, c)
        heading[0] = h
        filled += 1


@pytest.mark.parametrize("impl", IMPLS)
def test_fills_no_less_than_the_most_space_rule(impl):
    from agents.greedy_space.standard import policy as greedy
    fill_move = IMPLS[impl]["fill_move"]
    rng = np.random.default_rng(9)
    ours = theirs = 0
    for _ in range(60):
        board = (rng.random((12, 12)) < 0.35).astype(np.uint8)
        heads = rng.integers(0, 12, (1, 2)).astype(np.int32)
        board[heads[0, 0], heads[0, 1]] = 1
        heading = rng.integers(0, 4, 1).astype(np.int8)
        alive = np.ones(1, np.bool_)
        a = walk(board, heads, heading, lambda b, hd, hg: fill_move(b, hd, hg, 0))
        g = walk(board, heads, heading, lambda b, hd, hg: greedy(b, hd, hg, alive, 0, 0.0))
        assert a <= IMPLS[impl]["usable"](board, heads[0, 0], heads[0, 1])
        ours, theirs = ours + a, theirs + g
    assert ours > theirs
