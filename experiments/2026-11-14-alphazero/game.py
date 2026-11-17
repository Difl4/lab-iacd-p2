"""The game for the AlphaZero pilot (14 Nov, Tiago: start from scratch, no territory anywhere): the engine's rules
(tron.optimized.rules.nb_step), plus SEALING. A rider whose region (the free cells it can reach) no living rival's
head touches is sealed: nothing anyone does changes it any more, so it leaves the simulation, frozen, and its death
turn is fixed:
  in a played game  turn + the cells our filler (nb_fill_move) actually fills + 1 (the move it dies on)
  inside a search   turn + nb_usable + 1 (the upper bound; check_fill.py measures the gap on small boards)
The game ends when no rider is left active (alive and not sealed). Scores: a rider's place among a set of riders as
(riders dying strictly before it + half the ties) / (count - 1): 1 = outlives everyone, 0 = dies first.

State arrays (tron.encoding): board (n, n) uint8, heads (R, 2) int32, heading (R,) int8, alive (R,) bool,
death (R,) int32 (-1 while alive or sealed), sealed (R,) bool, fixed (R,) int32 (a sealed rider's death turn).
"""
import os, sys
from pathlib import Path

import numpy as np
from numba import njit

# AZ_REPO: another copy of the team code (e.g. team main's agent as the gate's opponent); default this repository
REPO = Path(os.environ.get("AZ_REPO") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO))
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.engine import start_positions, DIRECTIONS  # noqa: E402
from tron.optimized.fill import nb_fill_move, nb_isolated, nb_usable  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

NEVER = 1 << 30


def new_game(size, riders, rng):
    board = np.zeros((size, size), np.uint8)
    st = start_positions(riders, size, rng)
    heads = np.array([[r, c] for r, c, _ in st], np.int32)
    heading = np.array([DIRECTIONS.index(d) for _, _, d in st], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    return dict(board=board, heads=heads, heading=heading, alive=np.ones(riders, np.bool_),
                death=np.full(riders, -1, np.int32), sealed=np.zeros(riders, np.bool_),
                fixed=np.full(riders, -1, np.int32), turn=0)


@njit(cache=True)
def step_active(board, heads, heading, alive, sealed, death, turn, moves):
    """One turn for the active riders (sealed ones stay frozen). Returns the new turn."""
    R = alive.shape[0]
    act = np.zeros(R, np.bool_)
    for i in range(R):
        act[i] = alive[i] and not sealed[i]
    turn = nb_step(board, heads, heading, act, death, turn, moves)
    for i in range(R):
        if alive[i] and not sealed[i] and not act[i]:
            alive[i] = False
    return turn


@njit(cache=True)
def fill_length(board, heads, heading, me):
    """Cells our filler enters from here before it is stuck (on a copy of the board)."""
    b = board.copy()
    h = heads.copy()
    hd = heading.copy()
    n = b.shape[0]
    count = 0
    while True:
        m = nb_fill_move(b, h, hd, me)
        d = (hd[me] + TURN[m]) % 4
        r = (h[me, 0] + DR[d]) % n
        c = (h[me, 1] + DC[d]) % n
        if b[r, c]:
            return count
        b[r, c] = 1
        h[me, 0] = r
        h[me, 1] = c
        hd[me] = d
        count += 1


@njit(cache=True)
def seal(board, heads, heading, alive, sealed, fixed, turn, exact):
    """Seal every active rider whose region no rival touches; its death turn from the filler (exact) or the bound."""
    R = alive.shape[0]
    for i in range(R):
        if alive[i] and not sealed[i] and nb_isolated(board, heads, alive, i):
            sealed[i] = True
            cells = fill_length(board, heads, heading, i) if exact else nb_usable(board, heads[i, 0], heads[i, 1])
            fixed[i] = turn + cells + 1


@njit(cache=True)
def active_count(alive, sealed):
    k = 0
    for i in range(alive.shape[0]):
        if alive[i] and not sealed[i]:
            k += 1
    return k


@njit(cache=True)
def final_death(alive, sealed, death, fixed):
    out = death.copy()
    for i in range(alive.shape[0]):
        if sealed[i]:
            out[i] = fixed[i]
        elif alive[i]:
            out[i] = NEVER
    return out


@njit(cache=True)
def places(dt, among):
    """Each rider's place among the riders in `among` (bool) by death turn dt (scores as in the module doc)."""
    R = dt.shape[0]
    k = 0
    for i in range(R):
        if among[i]:
            k += 1
    out = np.full(R, np.nan)
    for i in range(R):
        if not among[i]:
            continue
        s = 0.0
        for j in range(R):
            if j == i or not among[j]:
                continue
            if dt[j] < dt[i]:
                s += 1.0
            elif dt[j] == dt[i]:
                s += 0.5
        out[i] = s / max(1, k - 1)
    return out
