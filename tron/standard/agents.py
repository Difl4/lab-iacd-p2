"""Baseline policies for one rider. A policy returns a move: 0 forward, 1 left, 2 right.

Random numbers are passed in (`u`, uniform in [0, 1)), never drawn here, so the Numba twin in
`tron.optimized.agents` chooses exactly the same move, and batched games stay reproducible
across threads.
"""

from tron.encoding import DC, DR, TURN
from tron.standard.features import next_cells, space


def safe_random(board, heads, heading, alive, me, u):
    """A uniformly random move that does not enter a trail; forward when every move does."""
    n = board.shape[0]
    safe = []
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            safe.append(move)
    if not safe:
        return 0
    return safe[int(u * len(safe))]


def greedy_space(board, heads, heading, alive, me, u):
    """The move into the most reachable space, avoiding cells an opponent can also enter.

    The spec's sanity-check baseline: a flood-fill score, blind to what opponents do next beyond
    the head-on danger. Ties go to the first move in forward, left, right order; `u` is unused.
    """
    n = board.shape[0]
    contested = next_cells(board, heads, heading, alive, me)
    best, best_score = 0, (-1, -1)
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        r, c = (heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n
        if board[r, c]:
            continue
        board[r, c] = 1
        room = space(board, r, c)
        board[r, c] = 0
        score = (1 - int(contested[r, c]), room)
        if score > best_score:
            best, best_score = move, score
    return best


#: every baseline, by name — the same names exist in `tron.optimized.agents` with an nb_ prefix
POLICIES = {"safe_random": safe_random, "greedy_space": greedy_space}
