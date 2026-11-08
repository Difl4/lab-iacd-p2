"""Hand-built positions with a known right move, to measure how much search an agent needs to find it.

The trap: a wide room and a long narrow one, joined by a one-cell door; every other cell of the 128 x 128 torus is
filled. Rider 0 (A) runs along the wall inside the wide room towards the cell in front of the door; rider 1 (B) runs
down the long room towards the door. Whoever reaches that cell first decides: A first, and its trail shuts B in the
long room (A keeps the wide one); B first, and B is out in the wide room. A is `a` steps from it, B `b`, both
heading straight at it, so any turn costs two steps:

    trap(d, d + 1)   A to move: forward is the only move that shuts B in (the trap)
                     B to move: lost if A plays it right, but forward still gets out if A does not, and costs B
                     nothing (it fills the long room either way): the hopeless escape, a preference, not a duty
    trap(d + 1, d)   B to move: forward is the only move that gets out (the escape)

The distance d is the difficulty: how far ahead the search must see the race.
"""

import numpy as np

SIZE = 128
WIDE = (60, 90)                 # rows, columns of the wide room
LONG = 44                       # length of the long room (3 cells wide)
WALL = 63                       # the row between the rooms, with the door in it
DOOR_COL = 64
WIDE_COL0 = 19


def trap(a, b):
    """The position, with `play_args(i)` the play() arguments for rider i."""
    if not 1 <= a <= DOOR_COL - WIDE_COL0 or not 1 <= b <= LONG + 1:
        raise ValueError(f"A must be 1-{DOOR_COL - WIDE_COL0} and B 1-{LONG + 1} steps from the door")
    board = np.ones((SIZE, SIZE), np.uint8)
    wide = ((WALL + 1, WALL + 1 + WIDE[0]), (WIDE_COL0, WIDE_COL0 + WIDE[1]))
    long_room = ((WALL - LONG, WALL), (DOOR_COL - 1, DOOR_COL + 2))
    board[wide[0][0]:wide[0][1], wide[1][0]:wide[1][1]] = 0
    board[long_room[0][0]:long_room[0][1], long_room[1][0]:long_room[1][1]] = 0
    door, front = (WALL, DOOR_COL), (WALL + 1, DOOR_COL)
    board[door] = 0
    heads = np.array([[WALL + 1, DOOR_COL - a], [WALL + 1 - b, DOOR_COL]], np.int64)
    headings = ("east", "south")
    for r, c in heads:
        board[r, c] = 1

    def play_args(i):
        j = 1 - i
        return (board.copy(), (int(heads[i, 0]), int(heads[i, 1]), headings[i]),
                [(int(heads[j, 0]), int(heads[j, 1]), headings[j])])

    return dict(board=board, heads=heads, headings=headings, wide=wide, long=long_room, door=door, front=front,
                play_args=play_args)
