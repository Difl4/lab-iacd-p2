"""One 128² game of the best minimax against the submitted MCTS, saved as a tron.evaluate file only if the machine
never slept during it.

    python game.py --seed 6100000 --out results/seed_6100000.json

As experiments/2026-11-10-mm-vs-mcts-sizes/game.py: every call to an agent is watched on the wall clock, and a call,
or the gap since the last one, longer than GAP_S means the machine slept (or was starved), so the game stops without
a file (exit code 3) to be played again. Before it, a throwaway game with tiny budgets runs every seat's code
once, so nothing compiles inside a counted move. It is on 128², for 30 turns: the submitted MCTS's root prior
(agents/mcts/fovea_root.py) only works on 128², and raises on a smaller board.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from tron.evaluate import _report, code_fingerprint, load, play_recorded

LINEUP = ["agents.mcts.sharp:play",           # the submitted agent (root play.py), all cores
          "agents.mm_table.play:play",
          "agents.mm_brs.play:play",
          "agents.mm_paranoid_all.play:play",
          "agents.mm_maxn.play:play"]
SIZE, TURNS = 128, 2000
WARM_TURNS = 30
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
    """A short 128² game with every seat at a tiny budget, then the budgets and the measured lateness put back."""
    import agents.mcts.play as mcts
    from agents.mm_paranoid_all import search as paranoid     # mm_brs and mm_paranoid_all: fixed TIME_LIMIT
    from agents.mm_table import clock                         # mm_table and mm_maxn: the adaptive clock
    limit, clock_limit = paranoid.TIME_LIMIT, clock.LIMIT_S
    os.environ["MCTS_BUDGET_S"], paranoid.TIME_LIMIT, clock.LIMIT_S = "0.02", 0.02, 0.1
    try:
        play_recorded(plays, SIZE, WARM_TURNS, 1, 60.0)
    finally:
        del os.environ["MCTS_BUDGET_S"]
        paranoid.TIME_LIMIT, clock.LIMIT_S = limit, clock_limit
        mcts._late["worst"] = 0.0
        clock._worst[0] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    ap.add_argument("--size", type=int, default=SIZE, help="only for a quick test of the setup (the MCTS needs 128²)")
    ap.add_argument("--turns", type=int, default=TURNS, help="only for a quick test of the setup")
    ap.add_argument("--warm", action="store_true", help="only the warm-up (fills the compile cache), no game")
    a = ap.parse_args()
    plays = [load(spec) for spec in LINEUP]
    warm_up(plays)
    if a.warm:
        return
    plays = [watched(play) for play in plays]
    try:
        seats, moves = play_recorded(plays, a.size, a.turns, a.seed, 1.0)
    except Slept as e:
        print(f"seed {a.seed}: {e}; not saved", file=sys.stderr)
        sys.exit(SLEPT)
    report = _report(LINEUP, a.size, a.turns, [a.seed], [seats], code_fingerprint(), [moves])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    report.save(tmp)
    tmp.rename(out)
    print(report)


if __name__ == "__main__":
    main()
