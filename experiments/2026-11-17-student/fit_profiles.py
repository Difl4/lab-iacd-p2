"""Other teams' riders as profiles, for the table rider (table_rider.py): one per team, fitted on the staff's games
(archive sources weekly/*, every rider named by its team), open game only (riders not yet sealed off), our own team
left out. Per team:

  straight  P(keep straight | previous move, free moves, wall ahead) as the opponent table (2 x 2 x 5), each cell
            pulled toward the shared table (straight_staff_open.json) by PRIOR decisions
  toward    P(turn toward the side with more reachable cells | it turned, both turns free, the sides differ by
            more than 10%), pulled toward the pooled rate
  crash     P(moving into an occupied cell while a free move existed), per open decision, pulled toward the pooled

    python fit_profiles.py OUT.json
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tron import archive  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.features import nb_space  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

PRIOR = 20.0             # decisions the shared numbers are worth against a team's own (main's MCTS_COUNT)
US = "the-gummy-bears"
TABLE = REPO / "agents/mcts/weights/straight_staff_open.json"


def bucket(d):
    """Free cells straight ahead (0..9) -> the table's wall bucket 0..4 (1, 2, 3-4, 5-8, 9+)."""
    return 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3 if d <= 8 else 4


def shared_table():
    t = np.zeros((2, 2, 5))
    for key, p in json.loads(TABLE.read_text())["table"].items():
        prev, nfree, b = (int(x) for x in key.split(","))
        t[prev, nfree - 2, b - 1] = p
    return t


def decisions(record):
    """(team, kind, key, outcome) rows of one staff game, replayed: kind "straight" (key prev, nfree, bucket),
    "toward" and "crash"."""
    g = archive.load(record["id"])
    n = g["size"]
    names = record["seats"]
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    prev = np.zeros(len(heads), np.int32)
    sealed = np.zeros(len(heads), np.bool_)
    rows = []
    turn = 0
    while turn < len(moves) and alive.sum() > 1:
        for i in np.flatnonzero(alive):
            if names[i] == US:
                continue
            if not sealed[i] and nb_isolated(board, heads, alive, i):
                sealed[i] = True
            if sealed[i]:
                continue
            cells = [((heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n, (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n)
                     for m in range(3)]
            legal = [board[r, c] == 0 for r, c in cells]
            m = int(moves[turn][i])
            if not any(legal):
                continue
            rows.append((names[i], "crash", None, int(not legal[m])))
            if not legal[m] or sum(legal) < 2:
                continue
            if legal[0]:
                d = 0
                while d < 9 and board[(heads[i, 0] + DR[heading[i]] * (d + 1)) % n, (heads[i, 1] + DC[heading[i]] * (d + 1)) % n] == 0:
                    d += 1
                rows.append((names[i], "straight", (int(prev[i]), sum(legal) - 2, bucket(d)), int(m == 0)))
            if m != 0 and legal[1] and legal[2]:
                s = [nb_space(board, int(cells[k][0]), int(cells[k][1])) for k in (1, 2)]
                if max(s) > 1.1 * min(s):
                    rows.append((names[i], "toward", None, int(s[m - 1] == max(s))))
        for i in np.flatnonzero(alive):
            prev[i] = 0 if moves[turn][i] == 0 else 1
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    return rows


def fit(rows):
    shared = shared_table()
    pooled = {k: np.mean([o for _, kk, _, o in rows if kk == k]) for k in ("toward", "crash")}
    by = collections.defaultdict(list)
    for team, kind, key, o in rows:
        by[team].append((kind, key, o))
    out = {"pooled": {k: float(v) for k, v in pooled.items()}, "prior": PRIOR, "teams": {}}
    for team, rs in sorted(by.items()):
        n = np.zeros((2, 2, 5)); s = np.zeros((2, 2, 5))
        for kind, key, o in rs:
            if kind == "straight":
                n[key] += 1; s[key] += o
        table = (s + PRIOR * shared) / (n + PRIOR)
        prof = {"straight": table.tolist(), "decisions": int(n.sum())}
        for k in ("toward", "crash"):
            os_ = [o for kind, _, o in rs if kind == k]
            prof[k] = float((sum(os_) + PRIOR * pooled[k]) / (len(os_) + PRIOR))
            prof[k + "_n"] = len(os_)
        prof["straight_rate"] = float(s.sum() / max(1, n.sum()))
        out["teams"][team] = prof
    return out


def main():
    recs = [r for r in archive.index() if r["source"].startswith("weekly") and r.get("seats")]
    rows = [row for r in recs for row in decisions(r)]
    out = fit(rows)
    out["games"] = len(recs)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for team, p in out["teams"].items():
        print(f"{team:28s} decisions {p['decisions']:5d}  straight {p['straight_rate']:.3f}  toward {p['toward']:.3f} "
              f"(n {p['toward_n']})  crash {p['crash']:.4f} (n {p['crash_n']})")


if __name__ == "__main__":
    main()
