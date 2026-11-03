"""Readable version of the agent: write and test the idea here first.

policy(board, heads, heading, alive, me, u) -> 0 forward, 1 left, 2 right
  board   (n, n) uint8, 0 free / 1 trail   heads (R, 2) int32 row, col   heading (R,) int8 0 N 1 E 2 S 3 W
  alive   (R,) bool                        me    the rider to move       u       uniform in [0, 1)
Features to build on: tron.standard.features (space, territory, window, next_cells, move_features).
"""

from tron.encoding import DC, DR, TURN


def policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    for move in range(3):                     # replace: the first move that does not crash
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
