"""The other riders' moves, by the table of P(straight) the MCTS uses (experiments/2026-11-12-opponent-model).

The table gives the chance that a rider keeps straight on, from three facts: its previous move (straight or a
turn), how many free moves it has (2 or 3) and how many free cells it has straight ahead before a wall. The two
turns share the rest equally. It was fitted on the other teams' riders in the staff's games of 9-12 Nov, before
each rider was sealed off (weights/straight_staff_open.json, a copy of agents/mcts/weights/'s).

The search uses it in two ways:
- move_probs: the chance of each of a rider's three moves (0 for a move into a trail);
- predicted_move: the most likely move, for riders the search does not branch on.

The previous move is the only fact that needs memory: inside the search each rider's last simulated move, and
at the root what it did since our last call (root_prev).
"""

import json
from pathlib import Path

import numpy as np
from numba import njit

from tron.encoding import DC, DR, TURN

TABLE_FILE = Path(__file__).parent / "weights" / "straight_staff_open.json"


def load_table(path=TABLE_FILE):
    """P(straight) as an array [previous move (0 straight, 1 turned), free moves - 2, wall bucket]."""
    table = np.zeros((2, 2, 5))
    for key, p in json.loads(Path(path).read_text())["table"].items():
        prev, free, bucket = (int(x) for x in key.split(","))
        table[prev, free - 2, bucket - 1] = p
    return table


TABLE = load_table()


@njit(cache=True)
def wall_ahead(board, r, c, h, cap=9):
    """Free cells from (r, c) straight on in heading h before a trail, at most cap."""
    n = board.shape[0]
    d = 0
    while d < cap and board[(r + DR[h] * (d + 1)) % n, (c + DC[h] * (d + 1)) % n] == 0:
        d += 1
    return d


@njit(cache=True)
def wall_bucket(d):
    """The table's last axis for d free cells ahead: 1, 2, 3-4, 5-8, 9 or more."""
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


@njit(cache=True)
def move_probs(board, heads, heading, prev, i, table):
    """The chance of each of rider i's moves (forward, left, right); a move into a trail gets 0.
    With one free move it gets 1; with none, all three stay 0."""
    n = board.shape[0]
    r, c = heads[i, 0], heads[i, 1]
    free = np.zeros(3, np.bool_)
    for m in range(3):
        h = (heading[i] + TURN[m]) % 4
        free[m] = board[(r + DR[h]) % n, (c + DC[h]) % n] == 0
    probs = np.zeros(3)
    count = free.sum()
    if count == 0:
        return probs
    if count == 1 or not free[0]:          # no choice to model: the free moves alike
        for m in range(3):
            if free[m]:
                probs[m] = 1.0 / count
        return probs
    p = table[prev[i], count - 2, wall_bucket(wall_ahead(board, r, c, heading[i]))]
    probs[0] = p
    for m in (1, 2):
        if free[m]:
            probs[m] = (1.0 - p) / (count - 1)
    return probs


@njit(cache=True)
def predicted_move(board, heads, heading, prev, i, table):
    """Rider i's most likely move. Between two equally likely turns, the one with more free cells ahead
    (left on a tie). With no free move, forward."""
    probs = move_probs(board, heads, heading, prev, i, table)
    if probs[0] >= probs[1] and probs[0] >= probs[2]:
        return 0
    if probs[1] != probs[2]:
        return 1 if probs[1] > probs[2] else 2
    r, c = heads[i, 0], heads[i, 1]
    left = wall_ahead(board, r, c, (heading[i] + 3) % 4)
    right = wall_ahead(board, r, c, (heading[i] + 1) % 4)
    return 1 if left >= right else 2


_last = {}       # our head's cell at the last call -> (heads, heading) then, to read every rider's previous move


def root_prev(board, heads, heading, me):
    """Each rider's move before this call: 1 if it turned, 0 if it went straight (or nothing is known).
    A rider is matched with the one whose head was in the cell behind it at our last call, and it turned if
    its heading changed. The memory is found by our own head (rider `me`), so several of our riders in one
    process (or a new game) never mix."""
    n = board.shape[0]
    h = int(heading[me])
    last = _last.pop(((int(heads[me, 0]) - int(DR[h])) % n, (int(heads[me, 1]) - int(DC[h])) % n), None)
    if len(_last) > 64:            # riders of ours that died leave theirs behind
        _last.clear()
    _last[(int(heads[me, 0]), int(heads[me, 1]))] = (heads.copy(), heading.copy())
    prev = np.zeros(len(heads), np.int64)
    if last is None:
        return prev
    was = {(int(r), int(c)): int(d) for (r, c), d in zip(*last)}
    for i in range(len(heads)):
        h = int(heading[i])
        before = was.get(((int(heads[i, 0]) - int(DR[h])) % n, (int(heads[i, 1]) - int(DC[h])) % n))
        if before is not None:
            prev[i] = before != h
    return prev
