"""Which of our agents plays like a given team (1 Dec, Tiago: Encurralados, 3rd, is voronoi_greedy plus its opening;
maybe the others are predictable too)? N random open positions of TEAM (staff games 21 Nov - 1 Dec, before its seal),
and every candidate agent given the time the team itself spent on that very move (transcript ms; clocked minimax agents
get it as their limit, set inside the call; heuristics ignore it). Agreement with the team's real move: overall, on the
team's turns, on its fast (< 50 ms) and slow (> 200 ms) moves.
Each clocked agent also at the team's time x 0.1 and x 0.025 ("@10x", "@40x"): a team without Numba searches 10-50x
fewer positions in the same time (1 Dec, Tiago: some teams may run plain Python).
usage: policy_match.py RAW_DIR TEAM [N 150]"""
import collections, glob, importlib, json, os, re, sys, time
import numpy as np
from tron.optimized.fill import nb_isolated
import agents.mm_paranoid_all.search as _base, agents.mm_paranoid.search as _par, agents.mm_iterative.search as _it
import agents.mm_delay_loss.search as _dl, agents.mm_table.clock as _clock

RAW, TEAM = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 150
S = os.path.expanduser("~/lab-iacd-data/staff_rootcnn"); meta = json.load(open(f"{S}/meta.json"))
seed_to_gid = {json.loads(l)["staff_seed"]: json.loads(l)["id"] for l in open(os.path.expanduser("~/lab-iacd-data/staff_games/archive/index.jsonl"))}
D = ("north", "east", "south", "west"); line = re.compile(r"^\s*(\d+)\s+(\S+)\s+(forward|left|right)\s+([\d.]+)")
NAMES = ["voronoi_greedy", "greedy_space", "minimax", "mm_alphabeta", "mm_brs", "mm_brs_fast", "mm_brs_sm", "mm_brs_table",
         "mm_delay_loss", "mm_fill", "mm_iterative", "mm_maxn", "mm_mpmix", "mm_offensive", "mm_ordering", "mm_paranoid",
         "mm_paranoid_all", "mm_table"]
AG = {a: importlib.import_module(f"agents.{a}.play").play for a in NAMES}
UNCLOCKED = {"voronoi_greedy", "greedy_space", "minimax", "mm_alphabeta"}
VARIANTS = [(a, 1.0) for a in NAMES] + [(a, f) for a in NAMES if a not in UNCLOCKED for f in (0.1, 0.025)]


def with_clock(fn, seconds, *args):
    saved = [m.TIME_LIMIT for m in (_base, _par, _it, _dl)], _clock.LIMIT_S
    for m in (_base, _par, _it, _dl):
        m.TIME_LIMIT = seconds
    _clock.LIMIT_S = seconds + _clock.RESERVE_S
    try:
        return fn(*args)
    finally:
        for m, v in zip((_base, _par, _it, _dl), saved[0]):
            m.TIME_LIMIT = v
        _clock.LIMIT_S = saved[1]


cands = []
for f in sorted(glob.glob(RAW + "/*/*.txt")):
    if f.split("/")[-2] < "2026-11-21": continue
    txt = open(f).read().splitlines(); gid = seed_to_gid.get(int(re.search(r"seed (\d+)", txt[0]).group(1)))
    if gid not in meta or TEAM not in meta[gid]["seats"]: continue
    for l in txt:
        m = line.match(l)
        if m and m.group(2) == TEAM:
            cands.append((gid, int(m.group(1)) - 1, m.group(3), float(m.group(4))))
rng = np.random.default_rng(0); rng.shuffle(cands)
hits = collections.defaultdict(list); info = []; cache = {}
for gid, t, action, ms in cands:
    if len(info) >= N: break
    if gid not in cache: cache = {gid: np.load(f"{S}/{gid}.npz")}
    d = cache[gid]; H, Dh, A, laid = d["heads"], d["heading"], d["alive"], d["laid"]; i = meta[gid]["seats"].index(TEAM)
    if t >= A.shape[0] - 1 or not A[t, i]: continue
    b = ((laid >= 0) & (laid <= t)).astype(np.uint8); h = H[t].astype(np.int32); a = A[t].copy()
    if nb_isolated(b, h, a, i): continue
    riders = [(int(h[j, 0]), int(h[j, 1]), D[Dh[t, j]]) for j in range(len(a))]
    pos, opp = riders[i], [riders[j] for j in np.flatnonzero(a) if j != i]
    for name, f in VARIANTS:
        sec = min(1.4, max(0.002, f * ms / 1000.0))
        label = name if f == 1.0 else f"{name}@{int(round(1 / f))}x"
        hits[label].append(with_clock(AG[name], sec, b.tolist(), pos, opp) == action)
    info.append((action != "forward", ms))
info = np.array(info, float); turn, fast, slow = info[:, 0] == 1, info[:, 1] < 50, info[:, 1] > 200
print(f"by-time counts: 300-950 {int(((info[:, 1] >= 300) & (info[:, 1] < 950)).sum())}, 950-1100 {int(((info[:, 1] >= 950) & (info[:, 1] < 1100)).sum())}, 1100+ {int((info[:, 1] >= 1100).sum())}")
print(f"{TEAM}: {len(info)} open positions (turns {int(turn.sum())}, fast {int(fast.sum())}, slow {int(slow.sum())}; median ms {np.median(info[:, 1]):.0f})")
for name in sorted(hits, key=lambda n: -np.mean(hits[n])):
    v = np.array(hits[name], float)
    f = lambda m: f"{v[m].mean():.3f}" if m.sum() >= 10 else "  -  "
    ms_ = info[:, 1]; modes = ((ms_ >= 300) & (ms_ < 950), (ms_ >= 950) & (ms_ < 1100), ms_ >= 1100)
    print(f"  {name:22s} all {v.mean():.3f}  turns {f(turn)}  fast {f(fast)}  slow {f(slow)}  |  by time 300-950 {f(modes[0])}  950-1100 {f(modes[1])}  1100+ {f(modes[2])}")
