"""The time for one move, adapted to the machine (as agents/mcts/play.py's budget).

The tournament allows 1 s. We keep RESERVE_S for what our clock cannot see (the harness reading its own clock),
and twice the worst lateness measured so far in this process: how far past the deadline a search has returned,
since the deadline is only checked at each evaluation.
"""

import time

LIMIT_S = 1.0       # the tournament's limit per move (spec §4); experiments may lower it
RESERVE_S = 0.05    # the MCTS's reserve: 20 ms left only 18.7 ms on the staff's machine (9 Nov)
MIN_S = 0.05

_worst = [0.0]      # the worst lateness seen in this process, seconds


def deadline():
    """The time.perf_counter() by which the search must stop, starting now."""
    return time.perf_counter() + max(MIN_S, LIMIT_S - RESERVE_S - 2 * _worst[0])


def finished(stop):
    """Called when a move is chosen: remembers how late it came against the deadline `stop`."""
    _worst[0] = max(_worst[0], time.perf_counter() - stop)
