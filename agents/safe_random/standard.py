"""A uniformly random move that does not enter a trail; forward when every move does."""

from tron.encoding import DC, DR, TURN


def policy(board, heads, heading, alive, me, u):
    n = board.shape[0]
    safe = []
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            safe.append(move)
    if not safe:
        return 0
    return safe[int(u * len(safe))]
