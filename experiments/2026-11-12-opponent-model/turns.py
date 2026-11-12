"""When a rider turns with both turns free, does it turn toward the side with the longer free run? Staff games."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tron import archive
from tron.encoding import DC, DR, TURN
from tron.optimized.rules import nb_step

def run(board, r, c, h, n, cap=12):
    k = 0
    while k < cap and board[(r + DR[h] * (k + 1)) % n, (c + DC[h] * (k + 1)) % n] == 0:
        k += 1
    return k

tot = {}
for row in archive.query():
    if not row["source"].startswith("weekly"):
        continue
    g = archive.load(row["id"]); names, n = row["seats"], g["size"]
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    board = np.zeros((n, n), np.uint8); heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8); board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_); death = np.full(len(heads), -1, np.int32); turn = 0
    while turn < len(moves) and alive.sum() > 1:
        for i in np.flatnonzero(alive):
            m = int(moves[turn][i])
            if m == 0:
                continue
            hl, hr = (heading[i] + TURN[1]) % 4, (heading[i] + TURN[2]) % 4
            r, c = heads[i]
            if board[(r + DR[hl]) % n, (c + DC[hl]) % n] or board[(r + DR[hr]) % n, (c + DC[hr]) % n]:
                continue                                       # only one turn free: no choice of side
            left, right = run(board, (r + DR[hl]) % n, (c + DC[hl]) % n, hl, n), run(board, (r + DR[hr]) % n, (c + DC[hr]) % n, hr, n)
            if left == right:
                continue
            t = tot.setdefault(names[i], [0, 0]); t[0] += 1; t[1] += (m == 1) == (left > right)
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
print("P(turn toward the longer free run | turned, both turns free, runs differ):")
for name, (c, s) in sorted(tot.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
    print(f"  {name:28s} {s / c:.3f}  (n = {c})")
field = [v for k, v in tot.items() if k != "the-gummy-bears"]
print(f"field without us: {sum(s for _, s in field) / sum(c for c, _ in field):.3f} (n = {sum(c for c, _ in field)})")
