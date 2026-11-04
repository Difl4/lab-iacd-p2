"""Hand-built regions for the report's training example (not from the games): an irregular region with
rooms of different sizes, passages, a pillar, a staircase and dead-end pockets, and a smaller regular
rectangle. Each is a 128 x 128 board (1 = trail) with the head on an occupied cell next to the region."""

import numpy as np

N = 128
TOP, LEFT = 30, 30


def _board(rects, walls=(), head=None):
    board = np.ones((N, N), np.uint8)
    for r0, c0, h, w in rects:                       # carve free rectangles (relative to TOP, LEFT)
        board[TOP + r0:TOP + r0 + h, LEFT + c0:LEFT + c0 + w] = 0
    for r0, c0, h, w in walls:                       # put trails back inside (pillars, partitions)
        board[TOP + r0:TOP + r0 + h, LEFT + c0:LEFT + c0 + w] = 1
    hr, hc = TOP + head[0], LEFT + head[1]
    board[hr, hc] = 1
    return board, (hr, hc)


def irregular():
    rects = [
        (0, 0, 14, 16),        # room A, left, where the head starts (in its passage)
        (4, 16, 4, 6),         # 4-tall passage A -> B
        (0, 22, 18, 20),       # room B, the big one, with a pillar
        (18, 30, 1, 1), (19, 30, 1, 3), (20, 32, 1, 3), (21, 34, 1, 3), (22, 36, 1, 3),   # staircase down
        (23, 38, 9, 12),       # room C at the bottom of the staircase
        (14, 4, 10, 2),        # dead-end pocket below room A (2 wide)
        (24, 2, 2, 6),         # its foot, a small chamber
        (6, 42, 3, 8),         # side corridor off room B ...
        (2, 50, 10, 6),        # ... into room D
    ]
    walls = [(6, 28, 6, 6)]    # the pillar: a hole in room B
    return _board(rects, walls, head=(5, 16))


def regular(height=24, width=28):
    return _board([(0, 0, height, width)], head=(0, -1))
