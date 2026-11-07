"""agents/mm_delay_loss against the OPPONENTS nearest opponents at once, as one team (paranoid).

The paranoid rule (Sturtevant's thesis, section 4.2) turns an n-player game into a two-player one by
assuming every opponent plays against us. In each round we pick our move, then the team picks the
moves of all its living members together, knowing ours. A position is worth our territory minus the
territory of the whole team. We lose when we die, win when the whole team is dead, and a dead member
is just trail. Opponents outside the team stand still, as before; with OPPONENTS = 1 this is
agents/mm_delay_loss. Each team member multiplies the positions per round by 3, so the team is small.

Everything else is a copy of agents/mm_delay_loss/search.py (agents never import each other). The
depth reached depends on the machine, so the move can too. Ties go to the first move in forward,
left, right order; `u` is unused.
"""

import itertools
import time

import numpy as np

from tron.encoding import DC, DR, TURN
from tron.standard.rules import step

from tron.optimized.features import nb_territory

OPPONENTS = 2      # size of the team searched against: the nearest living opponents
TIME_LIMIT = 0.75  # seconds per move; the tournament allows 1 s
MAX_DEPTH = 64     # rounds; only reached when every line ends quickly
WIN = 10 ** 6      # value of a won position, above any territory difference

deadline = 0.0     # set by policy at the start of every move, checked before every evaluation


class OutOfTime(Exception):
    pass


def policy(board, heads, heading, alive, me, u):
    global deadline
    deadline = time.perf_counter() + TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, OPPONENTS)
    if not team:
        return best
    riders = [me, *team]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_))   # rider 0 us
    for depth in range(1, MAX_DEPTH + 1):
        try:
            move, value = search(state, depth)
        except OutOfTime:
            break                 # this depth did not finish: keep the move of the previous one
        best = move
        if abs(value) >= WIN:
            break                 # a sure win or loss: searching deeper cannot change it
    return best


def search(state, depth):
    """(best move, its value) of an alpha-beta search `depth` rounds deep."""
    best, alpha = 0, -np.inf
    for move in range(3):
        value = min_value(state, depth, move, alpha, np.inf)
        if value > alpha:
            best, alpha = move, value
    return best, alpha


def max_value(state, depth, alpha, beta):
    """Our turn: the best value over our three moves, stopping once it reaches beta."""
    alive = state[3]
    if depth == 0 or not alive[0] or not alive[1:].any():
        return evaluate(state, depth)
    value = -np.inf
    for move in range(3):
        value = max(value, min_value(state, depth, move, alpha, beta))
        if value >= beta:
            return value          # the team already has a reply that keeps us below this
        alpha = max(alpha, value)
    return value


def min_value(state, depth, my_move, alpha, beta):
    """The team's turn, knowing our move: the worst value for us over the joint moves of its living members."""
    members = [i for i in range(1, len(state[3])) if state[3][i]]
    value = np.inf
    for team_moves in itertools.product(range(3), repeat=len(members)):
        moves = [my_move] + [0] * (len(state[3]) - 1)      # dead riders do not move
        for i, move in zip(members, team_moves):
            moves[i] = move
        value = min(value, max_value(result(state, moves), depth - 1, alpha, beta))
        if value <= alpha:
            return value          # we already have a move worth at least this
        beta = min(beta, value)
    return value


def result(state, moves):
    """The state after every rider moves (on copies, so the parent state stays as it was)."""
    board, heads, heading, alive = (a.copy() for a in state)
    step(board, heads, heading, alive, np.full(len(alive), -1, dtype=np.int32), 0, moves)
    return board, heads, heading, alive


def evaluate(state, depth):
    """Win or loss (sooner is bigger, `depth` = rounds left) or draw, otherwise our territory minus the team's."""
    if time.perf_counter() > deadline:
        raise OutOfTime
    board, heads, _, alive = state
    if not alive[0]:
        return 0 if not alive[1:].any() else -WIN - depth
    if not alive[1:].any():
        return WIN + depth
    counts = nb_territory(board, heads, alive)
    return int(counts[0]) - int(counts[1:].sum())


def nearest_opponents(heads, alive, me, n, k):
    """The k living opponents closest to us on the torus (Manhattan distance), nearest first."""
    dist = {}
    for i in range(len(alive)):
        if i == me or not alive[i]:
            continue
        dr = abs(int(heads[i, 0]) - int(heads[me, 0]))
        dc = abs(int(heads[i, 1]) - int(heads[me, 1]))
        dist[i] = min(dr, n - dr) + min(dc, n - dc)
    return sorted(dist, key=dist.get)[:k]


def first_safe_move(board, heads, heading, me):
    """The first move that does not crash: played with no opponent left, or if depth 1 runs out of time."""
    n = board.shape[0]
    for move in range(3):
        h = (heading[me] + TURN[move]) % 4
        if board[(heads[me, 0] + DR[h]) % n, (heads[me, 1] + DC[h]) % n] == 0:
            return move
    return 0
