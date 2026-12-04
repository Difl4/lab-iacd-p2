"""Do teams switch mode in close situations (1 Dec, Tiago: some teams use minimax for duels; their per-move time should
show it)? Staff games 21 Nov - 1 Dec: each transcript's per-move times (MOVES: turn, team, action, ms) joined to the game's
arrays (staff_rootcnn, by staff_seed). Every 3rd turn while a rider is open (not sealed off): its move time, the BFS
distance from its head to the nearest other head, and whether voronoi_greedy predicts its move (from the board before it).
Per team: median ms by distance band; voronoi agreement by distance band and by fast (< 50 ms) / slow (> 200 ms) moves.
usage: time_mode.py RAW_DIR"""
import collections, glob, json, os, re, sys
import numpy as np
from tron.optimized.fill import nb_isolated
from agents.voronoi_greedy.play import play as VG

RAW = sys.argv[1]; S = os.path.expanduser("~/lab-iacd-data/staff_rootcnn")
meta = json.load(open(f"{S}/meta.json"))
seed_to_gid = {json.loads(l)["staff_seed"]: json.loads(l)["id"] for l in open(os.path.expanduser("~/lab-iacd-data/staff_games/archive/index.jsonl"))}
D = ("north", "east", "south", "west"); line = re.compile(r"^\s*(\d+)\s+(\S+)\s+(forward|left|right)\s+([\d.]+)")
BANDS = ((0, 3), (4, 8), (9, 16), (17, 999))


def dist_to_nearest(b, heads, alive, i):
    """BFS steps from rider i's head to the nearest cell next to another living head (999 if none)."""
    n = b.shape[0]; targets = set()
    for j in np.flatnonzero(alive):
        if j == i: continue
        r, c = int(heads[j, 0]), int(heads[j, 1])
        targets |= {((r + dr) % n, (c + dc) % n) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))}
    seen = {(int(heads[i, 0]), int(heads[i, 1]))}; frontier = list(seen); d = 0
    while frontier and d < 40:
        if any(x in targets for x in frontier): return d
        nxt = []
        for r, c in frontier:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                u = ((r + dr) % n, (c + dc) % n)
                if u not in seen and not b[u]:
                    seen.add(u); nxt.append(u)
        frontier = nxt; d += 1
    return 999


rec = collections.defaultdict(list)                     # team -> (ms, distance, agreed)
for f in sorted(glob.glob(RAW + "/*/*.txt")):
    if f.split("/")[-2] < "2026-11-21": continue
    txt = open(f).read().splitlines()
    seed = int(re.search(r"seed (\d+)", txt[0]).group(1)); gid = seed_to_gid.get(seed)
    if gid is None or gid not in meta: continue
    seats = meta[gid]["seats"]; d = np.load(f"{S}/{gid}.npz"); H, Dh, A, laid = d["heads"], d["heading"], d["alive"], d["laid"]
    ms = {}
    for l in txt:
        m = line.match(l)
        if m: ms[(int(m.group(1)), m.group(2))] = (m.group(3), float(m.group(4)))
    for t in range(0, A.shape[0] - 1, 3):
        b = ((laid >= 0) & (laid <= t)).astype(np.uint8); h = H[t].astype(np.int32); a = A[t].copy()
        riders = [(int(h[j, 0]), int(h[j, 1]), D[Dh[t, j]]) for j in range(len(a))]
        for i in np.flatnonzero(a):
            team = seats[i]; key = (t + 1, team)              # the transcript counts turns from 1
            if key not in ms or nb_isolated(b, h, a, i): continue
            action, msv = ms[key]
            pred = VG(b.tolist(), riders[i], [riders[j] for j in np.flatnonzero(a) if j != i])
            rec[team].append((msv, dist_to_nearest(b, h, a, i), pred == action))
print("per team, open moves every 3rd turn: median ms by distance to the nearest rider | voronoi_greedy agreement by distance | by speed")
hdr = " ".join(f"d{lo}-{hi if hi < 999 else '+'}" for lo, hi in BANDS)
print(f"{'team':28s} {'n':>5s}  ms: {hdr}   agree: {hdr}   agree fast<50 / slow>200")
for team, v in sorted(rec.items(), key=lambda kv: kv[0]):
    v = np.array(v, float); out = [team[:28].ljust(28), f"{len(v):5d} "]
    out.append(" ".join(f"{np.median(v[(v[:, 1] >= lo) & (v[:, 1] <= hi), 0]) if ((v[:, 1] >= lo) & (v[:, 1] <= hi)).sum() >= 20 else float('nan'):6.0f}" for lo, hi in BANDS))
    out.append("  " + " ".join(f"{v[(v[:, 1] >= lo) & (v[:, 1] <= hi), 2].mean() if ((v[:, 1] >= lo) & (v[:, 1] <= hi)).sum() >= 20 else float('nan'):6.2f}" for lo, hi in BANDS))
    fast, slow = v[v[:, 0] < 50, 2], v[v[:, 0] > 200, 2]
    out.append(f"   {fast.mean() if len(fast) >= 20 else float('nan'):.2f} ({len(fast)}) / {slow.mean() if len(slow) >= 20 else float('nan'):.2f} ({len(slow)})")
    print(" ".join(out))
