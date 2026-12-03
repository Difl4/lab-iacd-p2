"""Which of our agents imitates a tournament team best, phase by phase (1 Dec, Tiago: mix our heuristics with the team
networks; their agents likely have phases)? On a sample of the team's test-day rows (team_rows, 27/30 Nov + 1 Dec), the
position rebuilt from the game's arrays, and each candidate's move compared with the move the team made: the clone
network (team_<team>.npz via field2's Clone.inputs path, trail from the game's own `who`), greedy_space, voronoi_greedy,
mm_alphabeta, minimax. Phases: open 0-50 / 50-200 / 200+ (rider not yet sealed off), and sealed (after its seal).
usage: phase_agree.py TEAM [N_PER_PHASE 400]"""
import collections, importlib, json, os, sys
import numpy as np
import torch, torch.nn.functional as TF
from tron.optimized.fill import nb_isolated
from tron.optimized.features import nb_voronoi_owner
from agents.mcts import trail_cnn as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heada_train_head import Head

team = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
S = os.path.expanduser("~/lab-iacd-data/staff_rootcnn"); meta = json.load(open(f"{S}/meta.json"))
DIRS = ("north", "east", "south", "west"); MOVES = ("forward", "left", "right"); DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)
AGENTS = {a: importlib.import_module(f"agents.{a}.play").play for a in ("greedy_space", "voronoi_greedy", "mm_alphabeta", "minimax")}
dev = C.device(); W = C._load(dev)
net = None
if os.path.exists(f"{os.path.dirname(os.path.abspath(__file__))}/team_{team}.npz"):
    net = Head(); z = np.load(f"{os.path.dirname(os.path.abspath(__file__))}/team_{team}.npz")
    net.load_state_dict({k: torch.as_tensor(z[k]) for k in net.state_dict()}); net.to(dev).eval()


@torch.inference_mode()
def net_move(x, r, c, hd, legal):
    h = torch.from_numpy(x[None]).to(dev)
    h = TF.relu(TF.conv2d(TF.pad(h, (1, 1, 1, 1), mode="circular"), W["stem/weight"], W["stem/bias"]))
    for k, d in enumerate(C.DILATIONS):
        h = h + TF.relu(TF.conv2d(TF.pad(h, (d, d, d, d), mode="circular"), W[f"layers/{k}/weight"], W[f"layers/{k}/bias"], dilation=d))
    h = h[0].float().cpu().numpy(); n = h.shape[-1]
    rr, cc = np.arange(r - 4, r + 5) % n, np.arange(c - 4, c + 5) % n
    p = np.ascontiguousarray(np.rot90(h[:, rr[:, None], cc[None, :]], k=int(hd), axes=(-2, -1)))
    lg = net(torch.from_numpy(p[None]).to(dev)).cpu().numpy()[0]
    return int(np.argmax(np.where(legal, lg, -1e9)))


rows = []
for f in sorted(os.listdir(os.path.expanduser(f"~/lab-iacd-data/cnn2/team_rows/{team}"))):
    R = np.load(os.path.expanduser(f"~/lab-iacd-data/cnn2/team_rows/{team}/{f}"))
    if str(R["date"]) >= "2026-11-27":
        rows += [(f[:-4], int(t), int(i), int(m), l) for t, i, m, l in zip(R["t"], R["rider"], R["move"], R["legal"])]
rng = np.random.default_rng(0); rng.shuffle(rows)
hits = collections.defaultdict(lambda: collections.defaultdict(list)); count = collections.Counter(); cache = {}
for gid, t, i, move, legal in rows:
    if gid not in cache:
        cache = {gid: np.load(f"{S}/{gid}.npz")}
    d = cache[gid]; H, D, A, laid, who = d["heads"], d["heading"], d["alive"], d["laid"], d["who"]
    occ = (laid >= 0) & (laid <= t); b = occ.astype(np.uint8)
    h, hg, a = H[t].astype(np.int32), D[t].astype(np.int32), A[t].copy()
    phase = "sealed" if nb_isolated(b, h, a, i) else ("open 0-50" if t < 50 else ("open 50-200" if t < 200 else "open 200+"))
    if count[phase] >= N:
        continue
    count[phase] += 1
    pos = (int(h[i, 0]), int(h[i, 1]), DIRS[hg[i]]); opp = [(int(h[j, 0]), int(h[j, 1]), DIRS[hg[j]]) for j in range(len(a)) if a[j] and j != i]
    for name, fn in AGENTS.items():
        hits[phase][name].append(MOVES.index(fn(b.tolist(), pos, opp)) == move)
    if net is not None:
        owner = np.asarray(nb_voronoi_owner(b, h, a))
        x = C.inputs(owner, np.where(occ, who, -1), occ, h, hg, a)[i]
        hits[phase]["clone net"].append(net_move(x, pos[0], pos[1], hg[i], legal) == move)
    hits[phase]["straight"].append(move == 0)
    if all(count[p] >= N for p in ("open 0-50", "open 50-200", "open 200+", "sealed")):
        break
print(f"{team}: agreement with the team's real move, test days (n per phase: {dict(count)})")
names = ["clone net", "straight"] + list(AGENTS)
print(f"  {'phase':12s} " + " ".join(f"{n:>14s}" for n in names))
for ph in ("open 0-50", "open 50-200", "open 200+", "sealed"):
    print(f"  {ph:12s} " + " ".join(f"{np.mean(hits[ph][n]):14.3f}" if hits[ph][n] else f"{'-':>14s}" for n in names))
