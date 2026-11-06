"""For a window of k x k cells around the head: two regions identical inside it, whose best first moves are
opposite. Any policy that sees only that window plays the same move in both, so it is wrong in one of
them. The head is at the end of its own trail (arriving from the north) in a corridor that crosses the
whole window; outside it the corridor ends in a large room on one side and a small pocket on the other.
Checked for several k; the construction needs the corridor, the room and the pocket to fit on the torus.

    python window_proof.py
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from harvest import N, STEPS, longest_path, region_of  # noqa: E402
from tron.optimized.features import nb_window  # noqa: E402

K = 31                     # the size drawn in the report (the spec's example)
SIZES = (15, 31, 63)       # window sizes checked (the proposal's ablation lists 15, 31, 63, 127)
HEAD = (64, 64)
SOUTH = 2                  # heading: arrived from the north


def region(big_left, k=K):
    board = np.ones((N, N), np.uint8)
    r, c = HEAD
    arm = k // 2 + 3                           # the corridor leaves the window by 3 cells on each side
    room_w = min(24, (N - 2 * arm - 6) // 2)   # what still fits on the torus
    board[r, c - arm:c] = 0
    board[r, c + 1:c + arm + 1] = 0
    left_room = (slice(r - 10, r + 11), slice(c - arm - room_w, c - arm))
    right_room = (slice(r - 10, r + 11), slice(c + arm + 1, c + arm + 1 + room_w))
    left_pocket = (slice(r - 1, r + 2), slice(c - arm - 3, c - arm))
    right_pocket = (slice(r - 1, r + 2), slice(c + arm + 1, c + arm + 4))
    room, pocket = (left_room, right_pocket) if big_left else (right_room, left_pocket)
    board[room] = 0
    board[pocket] = 0
    return board


def optimum(board, first=None):
    """Proven longest path from the head; `first` restricts the first move to "esquerda" or "direita"."""
    mask = region_of(board, *HEAD)
    cells = [tuple(map(int, rc)) for rc in zip(*np.nonzero(mask))]
    index = {cell: i for i, cell in enumerate(cells)}
    nbr = np.full((len(cells), 4), -1, np.int64)
    for (r, c), i in index.items():
        for k, (dr, dc) in enumerate(STEPS):
            nbr[i, k] = index.get(((r + dr) % N, (c + dc) % N), -1)
    colour = np.array([(r + c) % 2 for r, c in cells], np.int64)
    starts = np.array([index[((HEAD[0] + dr) % N, (HEAD[1] + dc) % N)] for dr, dc in STEPS
                       if ((HEAD[0] + dr) % N, (HEAD[1] + dc) % N) in index
                       and (first is None or (dc < 0) == (first == "esquerda"))], np.int64)
    path, proven = longest_path(nbr, colour, starts, 2_000_000_000)
    return [cells[i] for i in path], bool(proven), len(cells)


def first_move(path):
    return "esquerda" if path[0][1] < HEAD[1] else "direita"


def check(k):
    """(windows identical, optimum, its first moves in A and B, best with the wrong first move)."""
    a, b = region(True, k), region(False, k)
    same = bool(np.array_equal(nb_window(a, *HEAD, SOUTH, k), nb_window(b, *HEAD, SOUTH, k)))
    path_a, proven_a, _ = optimum(a)
    path_b, proven_b, _ = optimum(b)
    wrong, _, _ = optimum(a, "direita" if first_move(path_a) == "esquerda" else "esquerda")
    return same and proven_a and proven_b, len(path_a), first_move(path_a), first_move(path_b), len(wrong)


def main():
    for k in SIZES:
        ok, best, move_a, move_b, wrong = check(k)
        print(f"window {k}x{k}: identical windows and proven optima: {ok}; optimum {best}, first move A {move_a}, "
              f"B {move_b}; wrong first move at most {wrong}")


if __name__ == "__main__":
    main()
