"""data/import_games.py reads the staff's transcripts in both formats: the start in each result row (9–10 Nov) and
a START section (11 Nov on, when the territory and start columns left the table)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from import_games import parse_transcript  # noqa: E402

OLD = """TRON game 02 | seed 2 | 16x16 torus | 1000 ms/move | played 2026-11-09T04:30:23

RESULT: a wins (last rider standing) after 3 turns

board  team                 rank  survived  territory   avg ms   max ms  t/o  err  start       end
B/b    b                       2         2          0     1.00     2.00    0    0  3,5 N       self-crash
A/a    a                       1         3        166   485.56   962.94    0    0  7,9 E       (survived)

FINAL BOARD (capital letter = trail, small letter = head)
+----+
MOVES: turn, team, action, ms (! = incident)
   1 a                  forward     1.0
   1 b                  left        2.0
   2 b                  right       1.0
   2 a                  left        1.0
   3 a                  forward     1.0
"""

NEW = """TRON game 01 | seed 9 | 16x16 torus | 1000 ms/move | played 2026-11-10T22:23:03

RESULT: a wins (last rider standing) after 3 turns

board  team                         rank  survived   avg ms   max ms  t/o  err  end
B/b    b                               2         2     1.00     2.00    0    0  self-crash
A/a    a                               1         3   485.56   962.94    0    0  (survived)

FINAL BOARD (capital letter = trail, small letter = head)
+----+
START: team, x,y, heading ((0,0) is the top-left cell: x grows rightwards, y grows downwards)
     b                          3,5 N
     a                          7,9 E
MOVES: turn, team, action, ms (! = incident)
   1 a                  forward     1.0
   1 b                  left        2.0
   2 b                  right       1.0
   2 a                  left        1.0
   3 a                  forward     1.0
"""


def check(g):
    assert g["game"] == 2 or g["game"] == 1
    assert g["size"] == 16 and g["teams"] == ["b", "a"]                   # the table's order
    assert g["starts"].tolist() == [[5, 3, 0], [9, 7, 1]]                 # row, col, heading: x,y is col,row
    assert g["ranks"] == [2.0, 1.0] and g["max_ms"] == [2.0, 962.94]
    assert g["moves"].tolist() == [[1, 0], [2, 1], [0, 0]]                # turn x seat, F=0 L=1 R=2; a missing move is forward


def test_the_old_format_with_the_start_in_the_row():
    check(parse_transcript(OLD))


def test_the_new_format_with_a_start_section():
    check(parse_transcript(NEW))
