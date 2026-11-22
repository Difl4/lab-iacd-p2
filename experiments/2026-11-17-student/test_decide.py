"""decide.py: the night gate stops only when the seat is clearly behind every base (or at the cap)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decide as D  # noqa: E402

S, A, B = "s:play", "a:play", "b:play"


def games(tmp, ranks):
    for k, (s, a, b) in enumerate(ranks):
        json.dump({"lineup": [S, A, B], "results": [[{"rank": s}, {"rank": a}, {"rank": b}]]},
                  open(tmp / f"seed_{k}.json", "w"))
    return D.per_game([str(tmp)])


def test_clearly_behind_both_stops(tmp_path):
    g = games(tmp_path, [(9 + k % 2, 4, 5) for k in range(12)])
    assert len(g) == 12 and D.decide(g, S, [A, B], 48)[0] == "stop"


def test_behind_one_only_or_unclear_extends(tmp_path):
    g = games(tmp_path, [(5 + k % 3, 4, 7 - k % 2) for k in range(12)])
    assert D.decide(g, S, [A, B], 48)[0] == "extend"


def test_the_cap_stops(tmp_path):
    g = games(tmp_path, [(5 + k % 3, 5, 6) for k in range(12)])
    assert D.decide(g, S, [A, B], 12)[0] == "stop" and D.decide(g, S, [A, B], 13)[0] == "extend"
