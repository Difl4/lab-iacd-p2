"""One game of the kept-space arena (experiments/2026-11-17-kept-space; copied from 2026-11-17-mm-opponent-table), saved
as a tron.evaluate file only if the machine never slept during it. Seats are rotated by the seed, so every variant
sits everywhere in turn.

    python game.py --seed 9600000 --size 128 --out results/128/seed_9600000.json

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

#: 17 riders on 128², as the tournament: five MCTS variants (run.py sets each one's MCTS_<NAME>_<seat>), two seats
#: each, and seven riders that are not ours: three voronoi_greedy (they wall their neighbours off and seal early, as
#: the other teams do) and four of the team's minimax, two of them with the opponent table.
OURS = ["agents.mcts.play:play",                # A: the submitted agent (net1 + the staff table + the count)
        "agents.mcts.play:play_b",              # B: A with the life leaf
        "agents.mcts.play:play_c",              # C: A with the nearest opponent hostile, half the time
        "agents.mcts.play:play_d",              # D: A with a rollout of 8 steps
        "agents.mcts.play:play_e"]              # E: B + C + D + the soft root cut (x 0.2)
OTHERS = ["agents.voronoi_greedy.play:play"] * 3 + ["agents.mm_brs_table.play:play", "agents.mm_table.play:play",
                                                    "agents.mm_ordering.play:play", "agents.mm_paranoid_all.play:play"]
BASE = OURS * 2 + OTHERS
MM_TIME = 0.25   # seconds per move for every minimax: the same for all, so only the opponent model differs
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
    set_time(0.02)
    try:
        play_recorded(plays, 24, 2000, 1, 60.0)                 # 17 riders need a side of 17 or more
    finally:
        set_time(MM_TIME)
        mcts._late["worst"] = 0.0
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
    k = (a.seed or 0) % len(BASE)
    lineup = BASE[k:] + BASE[:k]
    plays = [load(spec) for spec in lineup]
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
    report = _report(lineup, a.size, 2000, [a.seed], [seats], code_fingerprint(), [moves])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    report.save(tmp)
    tmp.rename(out)
    print(report)


if __name__ == "__main__":
    main()
