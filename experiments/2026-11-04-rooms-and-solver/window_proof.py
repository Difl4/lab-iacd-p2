"""Two regions identical inside the 31 x 31 window around the head, whose best first moves are opposite:
any policy that sees only that window plays the same move in both, so it is wrong in one of them.
The head is at the end of its own trail (arriving from the north) in a corridor that crosses the whole
window; outside the window the corridor ends in a large room on one side and a small pocket on the other.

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

K = 31                     # the window the spec suggests
HEAD = (64, 64)
SOUTH = 2                  # heading: arrived from the north


def region(big_left):
    board = np.ones((N, N), np.uint8)
    r, c = HEAD
    board[r, c - 30:c] = 0                     # corridor to the left, past the window (half-width 15)
    board[r, c + 1:c + 31] = 0                 # and to the right
    room = (slice(r - 10, r + 11), slice(c - 54, c - 30)) if big_left else (slice(r - 10, r + 11), slice(c + 31, c + 55))
    pocket = (slice(r - 1, r + 2), slice(c + 31, c + 34)) if big_left else (slice(r - 1, r + 2), slice(c - 33, c - 30))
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


def main():
    a, b = region(True), region(False)
    same = np.array_equal(nb_window(a, *HEAD, SOUTH, K), nb_window(b, *HEAD, SOUTH, K))
    for name, board in (("A", a), ("B", b)):
        path, proven, size = optimum(board)
        wrong = "direita" if first_move(path) == "esquerda" else "esquerda"
        other, _, _ = optimum(board, wrong)
        print(f"region {name}: {size} cells; optimum {len(path)} ({'proven' if proven else 'not proven'}), first move "
              f"{first_move(path)}; starting {wrong}: at most {len(other)}")
    print(f"31 x 31 windows identical: {same}")


if __name__ == "__main__":
    main()
