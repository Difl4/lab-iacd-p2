"""Do teams change their agents between runs (1 Dec, Tiago: they may be reverse-engineering too, and adapt)? Per team and
tournament day (staff games 9 Nov - 1 Dec, >= 6 riders): on open moves (not sealed off; every 3rd turn) the agreement
with voronoi_greedy, the median ms per move (transcripts) and the share of turns. A step between days = a new agent.
usage: drift.py RAW_DIR"""
import collections, glob, json, os, re, sys
import numpy as np
from tron.optimized.fill import nb_isolated
from agents.voronoi_greedy.play import play as VG

RAW = sys.argv[1]; S = os.path.expanduser("~/lab-iacd-data/staff_rootcnn"); meta = json.load(open(f"{S}/meta.json"))
seed_to_gid = {json.loads(l)["staff_seed"]: json.loads(l)["id"] for l in open(os.path.expanduser("~/lab-iacd-data/staff_games/archive/index.jsonl"))}
D = ("north", "east", "south", "west"); line = re.compile(r"^\s*(\d+)\s+(\S+)\s+(forward|left|right)\s+([\d.]+)")
R = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(RAW + "/*/*.txt")):
    day = f.split("/")[-2]; txt = open(f).read().splitlines()
    gid = seed_to_gid.get(int(re.search(r"seed (\d+)", txt[0]).group(1)))
    if gid not in meta: continue
    seats = meta[gid]["seats"]; d = np.load(f"{S}/{gid}.npz"); H, Dh, A, laid = d["heads"], d["heading"], d["alive"], d["laid"]
    ms = {}
    for l in txt:
        m = line.match(l)
        if m: ms[(int(m.group(1)) - 1, m.group(2))] = (m.group(3), float(m.group(4)))
    for t in range(0, min(A.shape[0] - 1, 400), 3):
        b = ((laid >= 0) & (laid <= t)).astype(np.uint8); h = H[t].astype(np.int32); a = A[t].copy()
        riders = [(int(h[j, 0]), int(h[j, 1]), D[Dh[t, j]]) for j in range(len(a))]
        for i in np.flatnonzero(a):
            key = (t, seats[i])
            if key not in ms or nb_isolated(b, h, a, i): continue
            action, msv = ms[key]
            agree = VG(b.tolist(), riders[i], [riders[j] for j in np.flatnonzero(a) if j != i]) == action
            R[seats[i]][day].append((agree, msv, action != "forward"))
days = sorted({d for v in R.values() for d in v})
print("per team and day (open moves, every 3rd turn): voronoi agreement / median ms / turn share   (- = < 30 moves)")
print(f"{'team':16s} " + " ".join(f"{d[5:]:>15s}" for d in days))
for team in sorted(R):
    cells = []
    for d in days:
        v = np.array(R[team].get(d, []), float)
        cells.append(f"{v[:, 0].mean():.2f}/{np.median(v[:, 1]):4.0f}/{v[:, 2].mean():.2f}" if len(v) >= 30 else f"{'-':>15s}")
    print(f"{team[:16]:16s} " + " ".join(f"{c:>15s}" for c in cells))
