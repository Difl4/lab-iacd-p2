"""A rider that plays like one of the other teams (fit_profiles.py): in each game it takes one team's profile, drawn
at its first move, and keeps it. Straight or turn by that team's table (previous move, free moves, wall ahead);
a turn goes to the side with more reachable cells with the team's rate; never into an occupied cell while a free
move exists (no team did, in ~70,000 open-game decisions). For branch games (branch.py): a field like the real one,
with its variety, instead of our own baselines.

    seat: experiments.2026-11-17-student.table_rider:play      (TABLE_RIDER_PROFILES: fit_profiles.py's file)

Several seats in one process (tron.evaluate plays a whole game in one) keep separate profiles: each is found again
by the cell its head came from.
"""
import json
import os
from pathlib import Path

import numpy as np

from tron.encoding import DC, DR, TURN, from_protocol, move_name
from tron.optimized.features import nb_space

DEFAULT = Path(os.path.expanduser("~/lab-iacd-data/student/profiles/teams.json"))
_profiles = {}
_seats = {}              # (row, col) of a head -> (team, previous move straight 0 / turned 1)


def profiles():
    path = os.environ.get("TABLE_RIDER_PROFILES", str(DEFAULT))
    if path not in _profiles:
        d = json.loads(Path(path).read_text())
        _profiles[path] = {t: dict(p, straight=np.asarray(p["straight"])) for t, p in d["teams"].items()}
    return _profiles[path]


def bucket(d):
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


def choose(profile, board, r, c, h, prev, rng):
    """The move (0 straight, 1 left, 2 right) this profile plays from (r, c) heading h."""
    n = board.shape[0]
    cells = [((r + DR[(h + TURN[m]) % 4]) % n, (c + DC[(h + TURN[m]) % 4]) % n) for m in range(3)]
    free = [m for m in range(3) if board[cells[m]] == 0]
    if not free:
        return 0
    if len(free) == 1:
        return free[0]
    if 0 in free:
        d = 0
        while d < 9 and board[(r + DR[h] * (d + 1)) % n, (c + DC[h] * (d + 1)) % n] == 0:
            d += 1
        if rng.random() < profile["straight"][prev, len(free) - 2, bucket(d)]:
            return 0
    turns = [m for m in free if m != 0]
    if len(turns) == 1:
        return turns[0]
    s = [nb_space(board, int(cells[m][0]), int(cells[m][1])) for m in (1, 2)]
    if max(s) <= 1.1 * min(s):
        return int(1 + rng.integers(2))
    big = 1 if s[0] > s[1] else 2
    return big if rng.random() < profile["toward"] else 3 - big


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    n = b.shape[0]
    r, c, h = int(heads[0, 0]), int(heads[0, 1]), int(heading[0])
    if int(np.count_nonzero(b)) <= len(heads):
        _seats.clear()                                   # a new game: every seat draws again
    rng = np.random.default_rng((r * 131 + c) * 1_000_003 + int(np.count_nonzero(b)) * 7 + n)
    came = ((r - int(DR[h])) % n, (c - int(DC[h])) % n)
    team, prev = _seats.pop(came, (None, 0))
    pro = profiles()
    if team is None:
        team = sorted(pro)[int(rng.integers(len(pro)))]
    m = choose(pro[team], b, r, c, h, prev, rng)
    nh = (h + int(TURN[m])) % 4
    _seats[((r + int(DR[nh])) % n, (c + int(DC[nh])) % n)] = (team, 0 if m == 0 else 1)
    return move_name(m)
