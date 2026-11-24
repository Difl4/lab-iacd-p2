"""MP-Mix (Zuckerman, Felner & Kraus, IJCAI 2009, §3, Algorithm 1): before every move, choose which search to run.

The values H are the territories (cells each living rider reaches first) of us and the team, our two nearest
living opponents: the riders our searches see and can reach. A rider on the other side of the board is not
compared, since no search of ours can attack it. leadingEdge = H[1] - H[2], the gap between the two best:

- we lead by >= TD: paranoid, here agents/mm_brs_fast (Best-Reply Search against every living opponent, the
  strongest of our minimax: +1.21 [+0.57; +1.86] places against mm_table at 1 s, experiments/2026-11-23-mm-vs-mcts-1s);
- a team member leads by >= TO: offensive against it, agents/mm_offensive (its target is that same leader);
- otherwise: agents/mm_maxn.

The paper compares only the two best because two leaders close together still weaken each other (§3). TD and TO
are in cells of territory; MP-Mix's thresholds are game-specific, to be tuned (task 10). Infinity turns a mode off:
both infinite is plain max-n, as the paper notes.
"""

from collections import Counter

import numpy as np

from agents.mm_brs_fast import search as brs
from agents.mm_maxn import search as maxn
from agents.mm_offensive import search as offensive
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all.search import OPPONENTS
from agents.mm_table.opponents import root_prev
from tron.optimized.features import nb_territory
from tron.optimized.fill import nb_fill_move, nb_isolated

TD = 200           # cells: we lead the team by at least this -> paranoid
TO = 200           # cells: a team member leads by at least this -> offensive against it

used = Counter()   # moves played in each mode, in this process (for the experiments)


def policy(board, heads, heading, alive, me, u):
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))
    team = nearest_opponents(heads, alive, me, board.shape[0], OPPONENTS)
    if not team:
        return first_safe_move(board, heads, heading, me)
    mode = choose(board, heads, alive, me, team)
    used[mode] += 1
    if mode == "paranoid":
        root_prev(board, heads, heading, me)    # keep the previous-move memory current for the next max-n move
        return brs.policy(board, heads, heading, alive, me, u)
    if mode == "offensive":
        return offensive.policy(board, heads, heading, alive, me, u)
    return maxn.policy(board, heads, heading, alive, me, u)


def choose(board, heads, alive, me, team):
    """Algorithm 1's choice: "paranoid", "offensive" or "maxn"."""
    counts = nb_territory(board, heads, alive)
    riders = [me, *team]
    h = sorted(((int(counts[i]), i) for i in riders), reverse=True)
    edge, leader = h[0][0] - h[1][0], h[0][1]
    if leader == me:
        return "paranoid" if edge >= TD else "maxn"
    return "offensive" if edge >= TO else "maxn"
