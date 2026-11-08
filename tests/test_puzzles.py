"""The trap puzzle: a wide room, a long narrow one, one door; who reaches the door first decides."""

import numpy as np
import pytest

from tron.encoding import heading_index
from tron.optimized.fill import nb_region
from tron.optimized.rules import nb_step
from tron.puzzles import LONG, WIDE, trap

F, L, R = 0, 1, 2


def _play(p, lines, turns):
    """Play both riders' scripted moves (a list per rider; forward once a list runs out) for `turns` turns."""
    board = p["board"].copy()
    heads = p["heads"].astype(np.int32).copy()
    heading = np.array([heading_index(h) for h in p["headings"]], np.int8)
    alive = np.ones(2, np.bool_)
    death = np.full(2, -1, np.int32)
    turn = 0
    for t in range(turns):
        moves = np.array([line[t] if t < len(line) else F for line in lines], np.int32)
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    return board, heads, alive


def _in_wide(p, rc):
    (r0, r1), (c0, c1) = p["wide"]
    return r0 <= rc[0] < r1 and c0 <= rc[1] < c1


def test_the_rooms_and_the_door():
    p = trap(5, 6)
    board = p["board"]
    (r0, r1), (c0, c1) = p["wide"]
    assert (r1 - r0, c1 - c0) == WIDE and board[r0:r1, c0:c1].sum() == 1          # empty but for A's head
    (q0, q1), (d0, d1) = p["long"]
    assert (q1 - q0, d1 - d0) == (LONG, 3) and board[q0:q1, d0:d1].sum() == 1     # empty but for B's head
    assert board[p["door"]] == 0 and board[p["front"]] == 0
    assert int((board == 0).sum()) == WIDE[0] * WIDE[1] + LONG * 3 + 1 - 2   # the rooms and the door, less the heads
    assert all(board[tuple(h)] == 1 for h in p["heads"])            # heads are trails, as in the game
    # the only way between the rooms is the door
    blocked = board.copy()
    blocked[p["door"]] = 1
    assert not nb_region(blocked, *p["heads"][1])[p["front"]]


@pytest.mark.parametrize("d", [2, 4, 8, 16, 32, 40])
def test_trap_forward_seals_b_and_a_turn_lets_it_out(d):
    p = trap(d, d + 1)
    board, heads, alive = _play(p, [[], []], d + 3)               # both straight ahead
    assert alive[0] and _in_wide(p, heads[0])
    sealed = nb_region(board, *heads[1]) if alive[1] else np.zeros_like(board, bool)
    assert not sealed[p["wide"][0][0]:p["wide"][0][1], p["wide"][1][0]:p["wide"][1][1]].any()
    # A turns once into the room, then takes the shortest way back to the door: two steps late, and B is out
    detour = [R, L] + [F] * (d - 1) + [L]
    board, heads, alive = _play(p, [detour, [F] * (d + 1) + [L]], d + 4)
    assert alive[1] and _in_wide(p, heads[1])


@pytest.mark.parametrize("d", [2, 4, 8, 16, 32, 40])
def test_escape_forward_gets_b_out_and_a_turn_gets_it_sealed(d):
    p = trap(d + 1, d)
    board, heads, alive = _play(p, [[], []], d + 2)
    assert alive[1] and _in_wide(p, heads[1])
    # B turns once in the long room and comes back: A closes the door first
    board, heads, alive = _play(p, [[], [L, R]], d + 4)
    sealed = nb_region(board, *heads[1]) if alive[1] else np.zeros_like(board, bool)
    assert not sealed[p["wide"][0][0]:p["wide"][0][1], p["wide"][1][0]:p["wide"][1][1]].any()


def test_each_rider_gets_the_play_protocol():
    p = trap(4, 5)
    for i in (0, 1):
        board, position, opponents = p["play_args"](i)
        assert board.shape == (128, 128) and len(opponents) == 1
        assert (position[0], position[1]) == tuple(p["heads"][i]) and position[2] == p["headings"][i]


@pytest.mark.parametrize("d", [2, 8, 32])
def test_running_for_the_door_costs_the_hopeless_rider_nothing(d):
    """Shut in either way (A plays it right): B's space left is about the same whether it ran down to the door (and
    turned in the last row of the long room when A got there first) or turned away at once. Running into the door
    cell itself would be death: walls on both sides."""
    from tron.optimized.fill import nb_usable
    p = trap(d, d + 1)
    spaces = []
    for line in ([F] * (d - 1) + [L], [L, R]):                    # run for it, or give up at once
        board, heads, alive = _play(p, [[], line], d)             # A is on the cell in front of the door
        assert alive[1] and board[p["front"]] == 1
        spaces.append(int(nb_usable(board, *heads[1])))
    assert abs(spaces[0] - spaces[1]) <= 0.05 * LONG * 3
