"""experiments/2026-12-03-root-seeds/agent_view.py records, beside the maps, each turn's numbers (_numbers.npz): the
move played as the transcript has it, and probability rows (net1, the 20 seeds, their mean, the root) that sum to 1."""
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAME = """TRON game 01 | seed 9 | 128x128 torus | 1000 ms/move | played 2026-12-05T22:23:03

RESULT: the-gummy-bears wins (last rider standing) after 6 turns

board  team                         rank  survived   avg ms   max ms  t/o  err  end
B/b    b                               2         2     1.00     2.00    0    0  self-crash
A/a    the-gummy-bears                 1         6   485.56   962.94    0    0  (survived)

FINAL BOARD (capital letter = trail, small letter = head)
+----+
START: team, x,y, heading ((0,0) is the top-left cell: x grows rightwards, y grows downwards)
     b                          30,50 N
     the-gummy-bears            70,90 E
MOVES: turn, team, action, ms (! = incident)
   1 the-gummy-bears    forward     1.0
   1 b                  left        2.0
   2 b                  right       1.0
   2 the-gummy-bears    left        1.0
   3 the-gummy-bears    forward     1.0
   3 b                  forward     1.0
   4 the-gummy-bears    right       1.0
   4 b                  forward     1.0
   5 the-gummy-bears    forward     1.0
   5 b                  forward     1.0
   6 the-gummy-bears    left        1.0
"""


def test_each_turns_numbers_are_recorded(tmp_path):
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("2026-12-05/01.txt", GAME)
    subprocess.run([sys.executable, str(ROOT / "experiments/2026-12-03-root-seeds/agent_view.py"), str(z),
                    "2026-12-05/01.txt", "--out", str(tmp_path)], check=True, cwd=ROOT)
    d = np.load(tmp_path / "view_2026-12-05_01_numbers.npz")
    n = len(d["turn"])
    assert n >= 2 and d["turn"].tolist() == list(range(n))
    assert d["played"].tolist() == [0, 1, 0, 2, 0, 1][:n]                  # our moves, F=0 L=1 R=2
    assert d["each"].shape == (n, 20, 3)
    for key in ("p_net", "mean", "prior"):
        assert np.allclose(d[key].sum(1), 1, atol=1e-4)
    assert np.allclose(d["each"].sum(2), 1, atol=1e-4)
    assert (tmp_path / "view_2026-12-05_01.json").exists()
