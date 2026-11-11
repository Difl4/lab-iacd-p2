"""One game of the lineup on one board, saved as a tron.evaluate file only if the machine never slept during it.

    python game.py --seed 5300000 --size 48 --out results/48/seed_5300000.json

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

from tron.evaluate import _report, code_fingerprint, load, play_recorded

LINEUP = ["agents.mm_fill.play:play",
          "agents.mm_ordering.play:play",
          "agents.mcts.play:play",       # MCTS_NET   = net0
          "agents.mcts.play:play_b",     # MCTS_NET_B = net1
          "agents.mcts.play:play_c",     # MCTS_NET_C = net2
          "agents.mcts.play:play_d"]     # MCTS_NET_D unset: no net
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
    """A short game with every seat at a tiny budget, then the budgets and the MCTS's lateness put back."""
    import agents.mcts.play as mcts
    from agents.mm_paranoid_all import search as minimax
    limit = minimax.TIME_LIMIT
    os.environ["MCTS_BUDGET_S"], minimax.TIME_LIMIT = "0.02", 0.02
    try:
        play_recorded(plays, 16, 2000, 1, 60.0)
    finally:
        del os.environ["MCTS_BUDGET_S"]
        minimax.TIME_LIMIT = limit
        mcts._late["worst"] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--size", type=int)
    ap.add_argument("--out")
    ap.add_argument("--warm", action="store_true", help="only the warm-up (fills the compile cache), no game")
    a = ap.parse_args()
    plays = [load(spec) for spec in LINEUP]
    warm_up(plays)
    if a.warm:
        return
    plays = [watched(play) for play in plays]
    try:
        seats, moves = play_recorded(plays, a.size, 2000, a.seed, 1.0)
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
