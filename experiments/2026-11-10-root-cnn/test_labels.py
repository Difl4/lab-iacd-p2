"""The structure labels on hand-made rooms and against brute force on random boards (pytest test_labels.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import cut, doors, moves, plugs, race  # noqa: E402

DR = (-1, 0, 1, 0)
DC = (0, 1, 0, -1)


def reach(board, head):
    """Cells reachable from the head through free cells (the head itself excluded)."""
    n = board.shape[0]
    seen = np.zeros_like(board, bool)
    todo = [tuple(head)]
    count = 0
    while todo:
        r, c = todo.pop()
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and not seen[rr, cc]:
                seen[rr, cc] = True
                count += 1
                todo.append((rr, cc))
    return count, seen


def two_rooms():
    """Room A (rows 2-5, cols 2-5), a one-cell corridor at (6, 3), room B (rows 7-10, cols 2-5); the head at (1, 3)
    enters A through (2, 3) only."""
    board = np.ones((16, 16), np.uint8)
    board[2:6, 2:6] = 0
    board[6, 3] = 0
    board[7:11, 2:6] = 0
    return board, np.array([1, 3])


def test_plugs_two_rooms():
    board, head = two_rooms()
    cut = plugs(board, head)
    expect = {(2, 3): 32, (5, 3): 17, (6, 3): 16, (7, 3): 15}       # the rest; corridor + B; B; B but its door cell
    assert {tuple(map(int, rc)): int(cut[tuple(rc)]) for rc in np.argwhere(cut)} == expect


def big_room():
    """two_rooms with room B grown to 8 x 8 (rows 7-14, cols 2-9): from (1, 3) the corridor leads to most cells."""
    board, head = two_rooms()
    board[7:15, 2:10] = 0
    return board, head


def test_race_to_the_corridor():
    board, head = big_room()
    other = np.array([[5, 6]])                              # in the wall beside room A's bottom-right cell
    choke, mine, theirs = race(board, head, other)
    # 81 cells in reach; the entrance, A's cell above the corridor, the corridor, B's cell below it
    assert {tuple(map(int, rc)) for rc in np.argwhere(choke)} == {(2, 3), (5, 3), (6, 3), (7, 3)}
    assert [int(mine[rc]) for rc in ((2, 3), (5, 3), (6, 3), (7, 3))] == [1, 4, 5, 6]
    assert [int(theirs[rc]) for rc in ((2, 3), (5, 3), (6, 3), (7, 3))] == [6, 3, 4, 5]
    assert mine[0, 0] == -1 and theirs[1, 3] == -1          # walls and heads are stepped onto by nobody
    # from the other side: its own entrance and the same corridor, none of which the first rider reaches sooner
    choke, mine, theirs = race(board, other[0], head[None])
    assert {tuple(map(int, rc)) for rc in np.argwhere(choke)} == {(5, 5), (5, 3), (6, 3), (7, 3)}
    assert not (choke & (theirs <= mine)).any()
    # alone, nobody else gets anywhere; with B as small as A no cell cuts off half of 33 and 20 cells
    assert (race(board, head, np.zeros((0, 2), np.int64))[2] == -1).all()
    small, head = two_rooms()
    assert {tuple(map(int, rc)) for rc in np.argwhere(race(small, head, other)[0])} == {(2, 3)}
    assert {tuple(map(int, rc)) for rc in np.argwhere(race(small, head, other, least=10)[0])} == {(2, 3), (5, 3)}


def test_moves_match_one_search_per_head():
    rng = np.random.default_rng(1)
    reached = 0
    for _ in range(20):
        board = (rng.random((20, 20)) < 0.3).astype(np.uint8)
        heads = rng.integers(0, 20, (3, 2))
        board[heads[:, 0], heads[:, 1]] = 1
        best = np.full((20, 20), -1)
        for h in heads:                                     # breadth first from each head on its own
            dist, todo = {}, [(tuple(h), 0)]
            while todo:
                (r, c), k = todo.pop(0)
                for d in range(4):
                    rc = ((r + DR[d]) % 20, (c + DC[d]) % 20)
                    if board[rc] == 0 and rc not in dist:
                        dist[rc] = k + 1
                        todo.append((rc, k + 1))
            for rc, k in dist.items():
                best[rc] = k if best[rc] < 0 else min(best[rc], k)
        assert np.array_equal(moves(board, heads), best)
        reached += int((best > 0).sum())
    assert reached >= 2000


def test_plugs_match_brute_force():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(30):
        board = (rng.random((20, 20)) < 0.35).astype(np.uint8)
        head = np.array(rng.integers(0, 20, 2))
        board[head[0], head[1]] = 1
        total, seen = reach(board, head)
        cut = plugs(board, head)
        for r, c in np.argwhere(seen):
            board[r, c] = 1
            after, _ = reach(board, head)
            board[r, c] = 0
            assert cut[r, c] == total - 1 - after, (r, c)
            checked += 1
        assert not cut[~seen].any()                     # nothing outside the rider's space is labelled
    assert checked > 1000                               # the population the check ran over


def test_doors_two_gaps():
    """Rider 0 owns cols 0-5, rider 1 cols 7-10; walls at cols 6 and 11, with gaps in col 6 at row 2 (width 1) and
    rows 6-8 (width 3), the gap cells owned by rider 1."""
    board = np.zeros((12, 12), np.uint8)
    board[:, 6] = 1
    board[:, 11] = 1
    board[2, 6] = 0
    board[6:9, 6] = 0
    owner = np.full((12, 12), -1, np.int64)
    owner[:, 0:6] = 0
    owner[:, 7:11] = 1
    owner[2, 6] = 1
    owner[6:9, 6] = 1
    w = doors(owner, board, 0)
    assert {tuple(map(int, rc)): int(w[tuple(rc)]) for rc in np.argwhere(w)} == {(2, 5): 1, (6, 5): 3, (7, 5): 3,
                                                                                  (8, 5): 3}


def openings(door):
    """Width per door cell by a plain breadth-first grouping (8-connected, on the torus): the independent check."""
    n = door.shape[0]
    width = np.zeros(door.shape, int)
    seen = np.zeros(door.shape, bool)
    for r0, c0 in np.argwhere(door):
        if seen[r0, c0]:
            continue
        group, todo = [], [(r0, c0)]
        seen[r0, c0] = True
        while todo:
            r, c = todo.pop()
            group.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = (r + dr) % n, (c + dc) % n
                    if door[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        todo.append((rr, cc))
        for r, c in group:
            width[r, c] = len(group)
    return width


def test_doors_match_brute_force():
    rng = np.random.default_rng(1)
    n = 24
    rows, cols = np.indices((n, n))
    checked = 0
    for _ in range(30):
        board = (rng.random((n, n)) < 0.3).astype(np.uint8)
        seeds = rng.integers(0, n, (6, 2))
        dist = [np.minimum(abs(rows - r), n - abs(rows - r)) + np.minimum(abs(cols - c), n - abs(cols - c)) for r, c in seeds]
        owner = np.array([0, 1, 1, 2, -2, 1])[np.argmin(dist, 0)]      # patches of riders 0-2 and of ties
        owner[board == 1] = -1
        i = 1
        door = np.zeros((n, n), bool)
        for r in range(n):
            for c in range(n):
                if owner[r, c] == i:
                    door[r, c] = any(board[(r + DR[d]) % n, (c + DC[d]) % n] == 0 and
                                     owner[(r + DR[d]) % n, (c + DC[d]) % n] != i for d in range(4))
        assert np.array_equal(doors(owner, board, i), openings(door))
        checked += int(door.sum())
    assert checked > 300                                # the population the check ran over


# ---- cuts that happened: lost cells and the line, between two turns of a game

def walk(n, paths):
    """Riders laying their cells in order, one each per turn, on an empty n x n torus: laid, heads (T + 1, R, 2)."""
    T = max(len(p) for p in paths) - 1
    laid = np.full((n, n), -1, np.int16)
    heads = np.zeros((T + 1, len(paths), 2), np.int64)
    for i, p in enumerate(paths):
        for t in range(T + 1):
            r, c = p[min(t, len(p) - 1)]
            heads[t, i] = (r, c)
            if laid[r, c] < 0:
                laid[r, c] = t
    return laid, heads


def loop_inwards():
    """One rider around the border of a 5 x 5 square (rows and columns 2-6), then one step inside it."""
    ring = ([(2, c) for c in range(2, 7)] + [(r, 6) for r in range(3, 7)] + [(6, c) for c in range(5, 1, -1)]
            + [(r, 2) for r in range(5, 2, -1)])
    return walk(16, [ring + [(3, 3)]])


def test_cut_a_rider_sealing_itself_in():
    laid, heads = loop_inwards()
    everything = np.ones((16, 16), np.bool_)
    lost, line = cut(laid, 5, 16, heads[5, 0], heads[16, 0], everything)
    assert lost.sum() == 256 - 16 - 9                      # all of the outside; it keeps the 8 cells left inside
    assert not lost[3:6, 3:6].any()
    # the ring's cells laid after turn 5, less its two corners among them (a corner has no inside cell at its sides);
    # not the rider's own cell inside
    assert line.sum() == 8 and line[laid > 5].sum() == 8 and not line[6, 6] and not line[6, 2] and not line[3, 3]
    # one turn before the ring closes nothing is lost yet, and nothing is a line
    lost, line = cut(laid, 5, 14, heads[5, 0], heads[14, 0], everything)
    assert lost.sum() == 0 and line.sum() == 0
    # only the lost cells of its own territory count, and the line borders those: here a territory of one column
    own = np.zeros((16, 16), np.bool_)
    own[:, 8] = True
    lost, line = cut(laid, 5, 16, heads[5, 0], heads[16, 0], own)
    assert lost.sum() == 16 and line.sum() == 8            # column 8 is far from the ring that took it: same line


def test_cut_a_line_across_a_room_takes_nothing_until_a_half_is_closed():
    """Tiago's sketch: a room with four doors, crossed from the top door to the bottom one by rider 1 while rider 0
    waits in the left half. Both halves stay joined through the outside. Then the left half's doors are filled."""
    n = 16
    walls = [(3, c) for c in (3, 4, 5, 9, 10, 11)] + [(11, c) for c in (3, 4, 5, 9, 10, 11)] \
        + [(r, 3) for r in (4, 5, 9, 10)] + [(r, 11) for r in (4, 5, 9, 10)]
    crossing = [(r, 6) for r in range(3, 12)]              # hugs the left edge of both doors (columns 6-8)
    left_doors = [(6, 3), (7, 3), (8, 3)]
    laid, heads = walk(n, [[(7, 5)], [(2, 6)] + crossing])
    for r, c in walls:
        laid[r, c] = 0
    everything = np.ones((n, n), np.bool_)
    lost, line = cut(laid, 0, 9, heads[0, 0], heads[9, 0], everything)
    assert lost.sum() == 0 and line.sum() == 0
    for k, (r, c) in enumerate(left_doors):
        laid[r, c] = 10 + k
    lost, line = cut(laid, 0, 12, heads[0, 0], heads[0, 0], everything)
    inside = 7 * 2 - 1                                      # rows 4-10, columns 4-5, less the rider's own cell
    assert lost.sum() == (n * n - (laid >= 0).sum()) - inside
    # the crossing along the room (the cell beside the rider's head too) and the filled door; the crossing's two
    # ends, in the walls' rows, have no kept cell at their sides
    assert line.sum() == 7 + 3
    assert all(line[r, 6] for r in range(4, 11)) and all(line[r, c] for r, c in left_doors)
    assert not line[laid == 0].any()                        # the walls stood before turn 0: never part of a line


def test_cut_a_corridor_filled_behind_the_rider_is_the_line():
    """Two rooms joined by a corridor three cells long; the rider rides from the left room through it into the right
    one. No filled cell has both rooms at its sides: the line is the whole corridor."""
    n = 16
    laid = np.zeros((n, n), np.int16)                       # walls everywhere, from before the game
    laid[4:9, 2:6] = -1                                     # the left room
    laid[4:9, 9:13] = -1                                    # the right room
    corridor = [(6, 6), (6, 7), (6, 8)]
    path = [(6, 4), (6, 5)] + corridor + [(6, 9)]
    for t, (r, c) in enumerate(path):
        laid[r, c] = t
    everything = np.ones((n, n), np.bool_)
    lost, line = cut(laid, 1, 5, np.array(path[1]), np.array(path[5]), everything)
    assert lost.sum() == 5 * 4 - 2 and lost[4:9, 2:6].sum() == lost.sum()
    assert {tuple(map(int, rc)) for rc in np.argwhere(line)} == set(corridor)
    # inside the corridor it has already lost the room behind it, to the cells it filled on the way
    lost, line = cut(laid, 1, 4, np.array(path[1]), np.array(path[4]), everything)
    assert lost.sum() == 5 * 4 - 2
    assert {tuple(map(int, rc)) for rc in np.argwhere(line)} == {(6, 6), (6, 7)}
    # and it loses nothing by standing still
    lost, line = cut(laid, 1, 1, np.array(path[1]), np.array(path[1]), everything)
    assert lost.sum() == 0 and line.sum() == 0


def crossed(walk, fresh, start):
    """Fewest cells of `fresh` on a walk through `walk` from the cells of `start` to each cell, both ends counted."""
    n = walk.shape[0]
    best = {rc: int(fresh[rc]) for rc in start}
    todo = list(start)
    while todo:
        r, c = todo.pop()
        for d in range(4):
            q = ((r + DR[d]) % n, (c + DC[d]) % n)
            if walk[q] and best[(r, c)] + int(fresh[q]) < best.get(q, 10 ** 9):
                best[q] = best[(r, c)] + int(fresh[q])
                todo.append(q)
    return best


def line_by_hand(could, kept, fresh, want, head_s, head_u):
    """A cell filled since s is on the line when the fewest such cells from the rider's side at u (its head, the cells
    it keeps) to it, plus the fewest from it to some lost piece, is that piece's own fewest. Walks go where the rider
    could at s: the cells it could reach and the one its head was on, counted as one more filled cell."""
    n = could.shape[0]
    walk = could.copy()
    walk[tuple(head_s)] = True
    line_cells, fresh = fresh, fresh.copy()
    fresh[tuple(head_s)] = True
    side = kept.copy()
    side[tuple(head_u)] = True
    walk &= ~side
    cells = [tuple(map(int, rc)) for rc in np.argwhere(walk)]
    beside = [q for q in cells if any(side[(q[0] + DR[d]) % n, (q[1] + DC[d]) % n] for d in range(4))]
    near = crossed(walk, fresh, beside)
    line = np.zeros((n, n), bool)
    left = {tuple(map(int, rc)) for rc in np.argwhere(want)}
    while left:
        piece = set(crossed(could & ~line_cells & ~kept, fresh, [next(iter(left))]))    # the free cells joined to it
        left -= piece
        back = crossed(walk, fresh, list(piece))
        total = min(near[q] for q in piece)
        for q in cells:
            if line_cells[q] and q in back and near[q] + back[q] - 1 == total:   # not behind the rider's side
                line[q] = True
    return line


def test_cut_against_brute_force_on_random_games():
    rng = np.random.default_rng(3)
    n, R, T, checked, with_loss, with_line, headed = 20, 4, 70, 0, 0, 0, 0
    for _ in range(25):
        heads = rng.integers(0, n, (R, 2))
        if len({tuple(h) for h in heads}) < R:
            continue
        laid = np.full((n, n), -1, np.int16)
        for h in heads:
            laid[h[0], h[1]] = 0
        H = [heads.copy()]
        alive = np.ones(R, bool)
        last = np.full(R, T)
        for t in range(1, T + 1):
            for i in np.flatnonzero(alive):
                free = [(rr, cc) for d in range(4)
                        for rr, cc in [((heads[i, 0] + DR[d]) % n, (heads[i, 1] + DC[d]) % n)] if laid[rr, cc] < 0]
                if not free:
                    alive[i], last[i] = False, t - 1
                    continue
                heads[i] = free[rng.integers(len(free))]
                laid[heads[i, 0], heads[i, 1]] = t
            H.append(heads.copy())
        for _ in range(12):
            i = int(rng.integers(R))
            s = int(rng.integers(0, last[i] + 1))
            u = int(min(last[i], s + rng.integers(1, 40)))
            own = rng.random((n, n)) < 0.7
            lost, line = cut(laid, s, u, H[s][i], H[u][i], own)
            now = ((laid >= 0) & (laid <= s)).astype(np.uint8)
            then = ((laid >= 0) & (laid <= u)).astype(np.uint8)
            could, kept = reach(now, H[s][i])[1], reach(then, H[u][i])[1]
            want = could & (then == 0) & ~kept & own
            assert (lost == want).all()
            fresh = (laid > s) & (laid <= u)
            assert (line == line_by_hand(could, kept, fresh, want, H[s][i], H[u][i])).all()
            assert not (line & ~fresh).any() and not line[tuple(H[u][i])]
            if want.any() and not line.any():   # only when what it lost was joined to the rest through its own head
                r, c = H[s][i]
                gone = could & (then == 0) & ~kept      # lost, its territory or not
                assert any(gone[(r + DR[d]) % n, (c + DC[d]) % n] for d in range(4))
                headed += 1
            with_line += bool(line.any())
            checked += 1
            with_loss += bool(want.any())
    # the comparison ran, on cases where cells were lost and a line was drawn
    assert checked >= 200 and with_loss >= 30 and with_line >= 30 and headed >= 1, (checked, with_loss, with_line, headed)
