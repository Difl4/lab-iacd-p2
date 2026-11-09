"""Replay a tournament transcript with our engine rules; check deaths; find our seal turn and region size."""
import re, sys
import numpy as np
from tron.encoding import from_protocol
from tron.standard.fill import isolated, region
DIRS = {"N": "north", "E": "east", "S": "south", "W": "west"}
ORDER = ("north", "east", "south", "west")
DEL = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
US = "the-gummy-bears"

def parse(path, swap):
    riders, moves, deaths, fast = {}, {}, {}, {}
    sec = None
    for line in open(path):
        if line.startswith("board  team"): sec = "hdr"; continue
        if line.startswith("FINAL BOARD"): sec = None
        if line.startswith("MOVES"): sec = "mv"; continue
        if sec == "hdr":
            m = re.match(r"(\w)/\w\s+(\S+)\s+\d+\s+(\d+)\s+\d+.*?(\d+),(\d+) ([NESW])\s+(.*)", line)
            if m:
                a, b = int(m.group(4)), int(m.group(5))
                r, c = (b, a) if swap else (a, b)
                riders[m.group(2)] = [r, c, DIRS[m.group(6)], True]
                deaths[m.group(2)] = (int(m.group(3)), m.group(7).strip())
        elif sec == "mv":
            m = re.match(r"\s*(\d+)\s+(\S+)\s+(\w+)\s+([\d.]+)", line)
            if m:
                moves.setdefault(int(m.group(1)), {})[m.group(2)] = m.group(3)
                if m.group(2) == US: fast[int(m.group(1))] = float(m.group(4))
    return riders, moves, deaths, fast

def turn(d, mv):
    i = ORDER.index(d) + {"forward": 0, "left": -1, "right": 1}[mv]
    return ORDER[i % 4]

def run(path, swap):
    riders, moves, deaths, fast = parse(path, swap)
    n = 128
    board = np.zeros((n, n), np.int64)
    for r in riders.values(): board[r[0], r[1]] = 1
    died = {}
    seal = None
    for t in sorted(moves):
        if US in moves[t] and riders[US][3] and seal is None:
            me = riders[US]
            opp = [(r[0], r[1], r[2]) for k, r in riders.items() if k != US and r[3]]
            b, heads, heading, alive = from_protocol(board, (me[0], me[1], me[2]), opp)
            if opp and isolated(b, heads, alive, 0):
                seal = (t, int(region(b, heads[0, 0], heads[0, 1]).sum()))
        claims = {}
        for k, mv in moves[t].items():
            r = riders[k]
            if not r[3]: continue
            r[2] = turn(r[2], mv)
            dr, dc = DEL[r[2]]
            r[0], r[1] = (r[0] + dr) % n, (r[1] + dc) % n
            claims.setdefault((r[0], r[1]), []).append(k)
        for cell, ks in claims.items():
            hit = board[cell] == 1 or len(ks) > 1
            board[cell] = 1
            for k in ks:
                if hit: riders[k][3] = False; died[k] = t
    ok = sum(died.get(k, deaths[k][0]) == deaths[k][0] or (k not in died and "survived" in deaths[k][1]) for k in riders)
    return ok, len(riders), died, deaths, seal, fast

if __name__ == "__main__":
    for path in sys.argv[1:]:
        for swap in (False, True):
            ok, total, died, deaths, seal, fast = run(path, swap)
            first_fast = next((t for t in sorted(fast) if fast[t] < 50), None)
            print(path.split("/")[-1], "swap" if swap else "rowcol", f"deaths match {ok}/{total}",
                  "| our seal (turn, region cells):", seal, "| first fast move:", first_fast,
                  "| we survived", deaths[US][0])
