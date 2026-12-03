"""One 128² game of 16 riders: 8 mm_brs_fair and 8 copies of the submission, the tournament's 1.5 s per move (tron.engine),
seats alternating. mm_brs_fair searches 1.25 s: the 0.25 s margin it has under 1 s.

    python game.py --seed 6500000 --out results/seed_6500000.json

As 2026-11-25-mm-vs-mcts-16/game.py: the MCTS seats share one `play`; a call, or a gap between two, longer than GAP_S
means the machine slept (exit code 3, nothing saved); a throwaway game with tiny budgets warms every seat up first.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from tron.engine import MOVE_LIMIT_S
from tron.evaluate import _report, code_fingerprint, load, play_recorded

FAIR, MCTS = "agents.mm_brs_fair.play:play", "play:play"        # the root play.py: submission/
FAIR_S = MOVE_LIMIT_S - 0.25
GAP_S, SLEPT = 3.0, 3


class Slept(BaseException):
    """Not an Exception: think() turns those into incidents, and this one must stop the game."""


last = [None]


def watched(play):
    def call(board, position, opponent_heads):
        start = time.time()
        if last[0] is not None and start - last[0] > GAP_S:
            raise Slept(f"{start - last[0]:.0f} s between two moves")
        move = play(board, position, opponent_heads)
        last[0] = time.time()
        if last[0] - start > GAP_S:
            raise Slept(f"a move took {last[0] - start:.0f} s")
        return move
    return call


def warm_up(plays):
    import submission.agents.mcts.play as mcts
    from agents.mm_paranoid_all import search as minimax
    minimax.TIME_LIMIT, os.environ["MCTS_BUDGET_S"] = 0.02, "0.02"
    try:
        play_recorded(plays, 128, 30, 1, 60.0)
    finally:
        del os.environ["MCTS_BUDGET_S"]
        minimax.TIME_LIMIT = FAIR_S
        mcts._late["worst"] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=2000, help="fewer only to test the setup")
    a = ap.parse_args()
    lineup = [(FAIR, MCTS)[(i + a.seed) % 2] for i in range(16)]
    plays = [load(spec) for spec in lineup]
    warm_up(plays)
    try:
        seats, moves = play_recorded([watched(p) for p in plays], 128, a.turns, a.seed, MOVE_LIMIT_S)
    except Slept as e:
        print(f"seed {a.seed}: {e}; not saved", file=sys.stderr)
        sys.exit(SLEPT)
    report = _report(lineup, 128, a.turns, [a.seed], [seats], code_fingerprint(), [moves])
    tmp = Path(a.out).with_suffix(f".tmp{os.getpid()}")
    report.save(tmp)
    tmp.rename(a.out)


if __name__ == "__main__":
    main()
