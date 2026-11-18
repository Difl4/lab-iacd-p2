"""One game of the lineup on one board (experiments/2026-11-17-mm-all-versions; from 2026-11-17-mm-opponent-table), saved as a tron.evaluate file only if the machine never slept during it.

    python game.py --seed 5700000 --size 128 --out results/128/seed_5700000.json

A sleep (laptop lid closed) freezes the process in the middle of a move; on waking, that move has taken minutes on
the wall clock, the engine counts it as a timeout, and the MCTS keeps the lateness and shrinks its budget for the rest
of the game. So every call to an agent is watched on the wall clock: a call, or the gap since the last one, longer
than GAP_S means the game no longer measures the agents, and it stops without a file (exit code 3) to be played again.
The file is written to a temporary name and renamed, so a file that exists is a whole game.

Before that game, a throwaway one on a small board with short budgets runs every agent's code once. The agents
compile what they need at import, but not all of it: the MCTS warms only the search of its own MCTS_NET, so the
first move of the seat without a net would compile its search inside play(), past the 1 s.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from agents.mm_paranoid_all import search as minimax
from agents.mm_table import clock
from tron.evaluate import _report, code_fingerprint, load, play_recorded

LINEUP = ["agents.mm_paranoid_all.play:play",
          "agents.mm_fill.play:play",           # + the fill once sealed off
          "agents.mm_ordering.play:play",       # + the previous depth's best moves first
          "agents.mm_table.play:play",          # + the riders outside the team move by the table, adaptive clock
          "agents.mm_brs.play:play",            # Best-Reply Search over every living opponent
          "agents.mm_brs_table.play:play",      # mm_brs + BRS+ by the table + unlikely replies cut
          "agents.mm_maxn.play:play",           # mm_table with max-n instead of paranoid
          "agents.mm_offensive.play:play"]      # mm_maxn, our levels attacking the leader of the team
MM_TIME = 0.25   # seconds per move for every minimax: the same for all, as in 2026-11-17-mm-opponent-table
GAP_S = 3.0      # a move takes at most ~1 s; between two moves of a game the engine needs milliseconds
SLEPT = 3


class Slept(BaseException):
    """Not an Exception: think() turns those into incidents, and this one must stop the game."""


class Watch:
    last = None


def watched(play):
    def call(board, position, opponent_heads):
        start = time.time()
        if Watch.last is not None and start - Watch.last > GAP_S:
            raise Slept(f"{start - Watch.last:.0f} s between two moves")
        move = play(board, position, opponent_heads)
        Watch.last = time.time()
        if Watch.last - start > GAP_S:
            raise Slept(f"a move took {Watch.last - start:.0f} s")
        return move
    return call


def warm_up(plays):
    """A short game with every seat at a tiny budget, then the budgets and the clock's lateness put back."""
    set_time(0.02)
    try:
        play_recorded(plays, 16, 2000, 1, 60.0)
    finally:
        set_time(MM_TIME)
        clock._worst[0] = 0.0


def set_time(seconds):
    """Every minimax searches `seconds` a move: the old ones by their TIME_LIMIT, the new ones by their clock."""
    minimax.TIME_LIMIT = seconds
    clock.LIMIT_S = seconds + clock.RESERVE_S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--size", type=int)
    ap.add_argument("--out")
    ap.add_argument("--warm", action="store_true", help="only the warm-up (fills the compile cache), no game")
    a = ap.parse_args()
    plays = [load(spec) for spec in LINEUP]
    warm_up(plays)
    set_time(MM_TIME)
    if a.warm:
        return
    plays = [watched(play) for play in plays]
    try:
        seats, moves = play_recorded(plays, a.size, 2000, a.seed, 1.0, stop_sealed=True)
    except Slept as e:
        print(f"seed {a.seed}, {a.size}²: {e}; not saved", file=sys.stderr)
        sys.exit(SLEPT)
    report = _report(LINEUP, a.size, 2000, [a.seed], [seats], code_fingerprint(), [moves])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    report.save(tmp)
    tmp.rename(out)
    print(report)


if __name__ == "__main__":
    main()
