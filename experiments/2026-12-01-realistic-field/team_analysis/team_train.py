"""A team clone (1 Dec, Tiago: stand-ins for the tournament teams as networks that play the move directly, no search):
a policy head on the frozen trail trunk's patch around the rider's head (heada_feats.py; team_data.py rows), trained on
one team's moves (train <= 25 Nov; 26 Nov picks the epoch; test 27 + 30 Nov and 1 Dec). Judged on the test days against
CONSTANT OFFSETS fitted on the training days (the team's straight/left/right habit, no board): mean log-likelihood of
the move made (softmax over legal moves) with a 95% CI by game for net - offsets, accuracy, and accuracy on the turns.
usage: team_train.py ROWS_DIR FEATS_DIR OUT.npz [--epochs 20] [--since DATE --test-from DATE]
With --since (1 Dec: teams change agents; drift.py): only games from DATE on; test = games from --test-from on, the
validation = the last 20% of the remaining games by date (the epoch choice); with --test-from == --since (one day only):
games split by a hash of their id (test 30%, validation 20%)."""
import argparse, glob, os, sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heada_train_head import Head  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rows"); ap.add_argument("feats"); ap.add_argument("out")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--since", default=None); ap.add_argument("--test-from", default=None)
a = ap.parse_args(); torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
import zlib
G = {"train": [], "val": [], "test": []}
items = []; TEST_IDS = []
for f in sorted(glob.glob(a.rows + "/*.npz")):
    R = np.load(f)
    if not len(R["t"]):
        continue
    items.append((str(R["date"]), os.path.basename(f), R, f))
if a.since is None:
    for day, name, R, f in items:
        s = "train" if day <= "2026-11-25" else ("val" if day == "2026-11-26" else "test")
        G[s].append((R, np.load(os.path.join(a.feats, name))["F"]))
        if s == "test": TEST_IDS.append(name[:-4])
else:
    win = sorted([x for x in items if x[0] >= a.since], key=lambda x: (x[0], x[1]))
    if a.test_from == a.since:
        for day, name, R, f in win:
            k = zlib.crc32(name.encode()) % 10
            G["test" if k < 3 else ("val" if k < 5 else "train")].append((R, np.load(os.path.join(a.feats, name))["F"]))
            if k < 3: TEST_IDS.append(name[:-4])
    else:
        rest = [x for x in win if x[0] < a.test_from]; cut = int(len(rest) * 0.8)
        for k, (day, name, R, f) in enumerate(win):
            s = "test" if day >= a.test_from else ("train" if k < cut else "val")
            G[s].append((R, np.load(os.path.join(a.feats, name))["F"]))
            if s == "test": TEST_IDS.append(name[:-4])


def stack(games):
    return dict(F=torch.as_tensor(np.concatenate([f for _, f in games])), y=torch.as_tensor(np.concatenate([r["move"] for r, _ in games])).long(),
                L=torch.as_tensor(np.concatenate([r["legal"] for r, _ in games])),
                g=np.concatenate([np.full(len(r["t"]), k) for k, (r, _) in enumerate(games)]))


D = {s: stack(v) for s, v in G.items()}
print({s: len(d["y"]) for s, d in D.items()}, flush=True)


def lp(z, d, idx=slice(None)):
    z = z.masked_fill(~d["L"][idx].to(z.device), -1e9)
    return torch.log_softmax(z, 1).gather(1, d["y"][idx].to(z.device)[:, None])[:, 0], z.argmax(1) == d["y"][idx].to(z.device)


bias = torch.zeros(3, requires_grad=True); ob = torch.optim.Adam([bias], lr=0.05)
for _ in range(300):
    l = -lp(bias.expand(len(D["train"]["y"]), 3), D["train"])[0].mean(); ob.zero_grad(); l.backward(); ob.step()
head = Head(p=D["train"]["F"].shape[-1]); nn.init.normal_(head.fc[-1].weight, std=0.01); head.to(dev)
opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)


@torch.no_grad()
def predict(d):
    head.eval()
    return torch.cat([head(d["F"][k:k + 4096].to(dev).float()).cpu() for k in range(0, len(d["y"]), 4096)])


n = len(D["train"]["y"]); best = (-1e9, None, 0)
for ep in range(a.epochs):
    head.train(); order = torch.as_tensor(rng.permutation(n))
    for k in range(0, n, 512):
        i = order[k:k + 512]
        loss = -lp(head(D["train"]["F"][i].to(dev).float()), D["train"], i)[0].mean(); opt.zero_grad(); loss.backward(); opt.step()
    v = lp(predict(D["val"]), D["val"])[0].mean().item()
    if v > best[0]:
        best = (v, {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}, ep + 1)
head.load_state_dict(best[1])
te = D["test"]; ln, hn = lp(predict(te), te); lo_, ho = lp(bias.detach().expand(len(te["y"]), 3), te)
ln, hn, lo_, ho = (x.detach().numpy() for x in (ln, hn, lo_, ho))
turn = te["y"].numpy() != 0; games = np.unique(te["g"])
diff = [np.mean(ln[r] - lo_[r]) for r in (np.concatenate([np.flatnonzero(te["g"] == x) for x in rng.choice(games, len(games))]) for _ in range(1000))]
print(f"kept epoch {best[2]}; TEST {len(te['y'])} rows, {len(games)} games: log-lik offsets {lo_.mean():.4f} net {ln.mean():.4f} "
      f"diff {ln.mean() - lo_.mean():+.4f} [{np.percentile(diff, 2.5):+.4f}, {np.percentile(diff, 97.5):+.4f}]; accuracy offsets {ho.mean():.3f} "
      f"net {hn.mean():.3f}; on turns offsets {ho[turn].mean():.3f} net {hn[turn].mean():.3f}")
from tron.optimized.fill import nb_isolated   # open moves only: the rider not yet sealed off (fill moves are easy, irrelevant)
_S = os.path.expanduser(os.environ.get("STAFF_DIR", "~/lab-iacd-data/staff_rootcnn")); openm = []
for (R, _), gid in zip(G["test"], TEST_IDS):
    z = np.load(f"{_S}/{gid}.npz"); H, A, laid = z["heads"], z["alive"], z["laid"]
    for t, i in zip(R["t"], R["rider"]):
        b = ((laid >= 0) & (laid <= t)).astype(np.uint8)
        openm.append(not nb_isolated(b, H[t].astype(np.int32), A[t].copy(), int(i)))
openm = np.array(openm, bool)
print(f"OPEN MOVES {openm.sum()} of {len(openm)}: accuracy offsets {ho[openm].mean():.3f} net {hn[openm].mean():.3f}; on turns offsets "
      f"{ho[openm & turn].mean():.3f} net {hn[openm & turn].mean():.3f} (turns {int((openm & turn).sum())}); log-lik net - offsets {(ln - lo_)[openm].mean():+.4f}")
np.savez(a.out, **{k: v.detach().cpu().numpy() for k, v in head.state_dict().items()}, kept_epoch=best[2])
