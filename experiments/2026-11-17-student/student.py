"""The student: the fast incremental net of 2026-11-10 (sparse whole-board features in the rider's frame, summed
first layer, two small dense layers; `../2026-11-10-whole-board-net/train.py`), trained on the stored 128x128 games
of our MCTS with targets from what happened (targets.py) and, with --context, the root CNN's context for the rider
(contexts.py) joined to the summed layer before the dense ones. --body u4: the foveated MLP of 13-14 Nov instead
(net1's window, the far board in 4x4 blocks from the root's frame, the nearest heads; 256-128), the context joined
to its input.

    python student.py OUT_DIR [--context CTX_DIR] [--epochs 4] [--per-epoch 1500000]

Targets: policy = the search's visits (full searches of at least 800 iterations, as before); value = three outputs,
the rider's place among the riders alive at t judged at t+100, at t+300 and at the end (the old target). The search's
own value is not a target: it predicts the final place worse than territory does (corr. 0.23 vs 0.29 at turns
100-300, 0.40 vs 0.52 at 300-500, 200,000 samples).

Reported on validation each epoch and on test at the end, per value output and per game phase (turns 0-100, 100-300,
300-500, 500+): the net's squared error and the territory score's, calibrated on training samples to that output;
and the net's top move against the search's most visited.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from depths import depth_pmf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deps import whole_board_train  # noqa: E402
W = whole_board_train()
os.environ.setdefault("FOVEA_LAYOUT", "u4")
sys.path.insert(0, str(HERE.parent / "2026-11-13-foveated-mlp" / "fovea"))
sys.path.insert(0, str(HERE.parents[1]))
import fovea as FV  # noqa: E402
from tron.standard.features import rider_window  # noqa: E402
from targets import HORIZONS, death_turns, place_at  # noqa: E402
from agents.mcts.value import BASIC, value_features  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
OUTPUTS = [f"place_at_{h}" for h in HORIZONS] + ["final_place"]
PHASES = ((0, 100), (100, 300), (300, 500), (500, 10**6))


class Games(W.Games):
    """W.Games plus each game's death turns and, with a context folder, its contexts (turns/10, riders, CTX)."""

    def __init__(self, folder, ids, ctx_dir=None, body="sum", facts=False):
        super().__init__(folder, ids)
        self.body = body
        self.facts = facts
        self.ctx = []
        for g, gid in zip(self.g, ids):
            g["death"] = death_turns(g["alive"])
            self.ctx.append(np.load(Path(ctx_dir) / f"{Path(gid).name}.npz")["ctx"] if ctx_dir else None)

    def values(self, k, t, i):
        g = self.g[k]
        t = min(t, len(g["alive"]) - 1)
        return np.array([place_at(g["alive"], g["vor"], g["death"], t, h)[i] for h in HORIZONS], np.float32)

    def dense(self, k, t, i, drift):
        """The u4 net's input (13-14 Nov): net1's 15x15 window and the alive count at t, the far board in 4x4 blocks
        seen from the frame `drift` turns earlier (the root's, as at play), the 8 nearest heads."""
        g = self.g[k]
        t = min(t, len(g["heads"]) - 1)
        lg = g["laid_grid"]
        board = ((lg >= 0) & (lg <= t)).reshape(W.N, W.N).astype(np.uint8)
        heads, heading, alive = g["heads"][t], g["heading"][t], g["alive"][t]
        t0 = max(0, t - drift)
        frame = (int(g["heads"][t0, i, 0]), int(g["heads"][t0, i, 1]), int(g["heading"][t0, i]))
        return self.dense_of(board, heads, heading, alive, i, frame)

    def children(self, k, t, i):
        """dense_of for each of rider i's moves at t (None: illegal, or onto a cell another rider entered): the
        position one turn on with every other rider's real move and ours replaced, seen from the frame at t (the
        root's): the sibling leaves a search compares. None when t is the game's last turn."""
        st = self.child_states(k, t, i)
        if st is None:
            return None
        frame, kids = st
        return [None if x is None else self.dense_of(*x, i, frame) for x in kids]

    def child_states(self, k, t, i):
        """(root frame, [(board, heads, heading, alive) or None per move]) behind children()."""
        g = self.g[k]
        if t >= len(g["heads"]) - 1:
            return None
        lg = g["laid_grid"]
        board = ((lg >= 0) & (lg <= t)).reshape(W.N, W.N).astype(np.uint8)
        heads, heading, alive = g["heads"][t].astype(np.int64), g["heading"][t].astype(np.int64), g["alive"][t]
        nh, nhd, nal = g["heads"][t + 1], g["heading"][t + 1], g["alive"][t + 1]
        b, ch, cg, ca = board.copy(), heads.copy(), heading.copy(), alive.copy()
        taken = set()
        for j in np.flatnonzero(alive):
            if j == i:
                continue
            if nal[j]:
                b[nh[j, 0], nh[j, 1]] = 1
                ch[j], cg[j] = nh[j], nhd[j]
                taken.add((int(nh[j, 0]), int(nh[j, 1])))
            else:
                ca[j] = False
        frame = (int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))
        out = []
        for m in range(3):
            h = (int(heading[i]) + int(TURN[m])) % 4
            r, c = (int(heads[i, 0]) + int(DR[h])) % W.N, (int(heads[i, 1]) + int(DC[h])) % W.N
            if board[r, c] or (r, c) in taken:
                out.append(None)
                continue
            b2, h2, g2 = b.copy(), ch.copy(), cg.copy()
            b2[r, c] = 1
            h2[i] = (r, c)
            g2[i] = h
            out.append((b2, h2, g2, ca))
        return frame, out

    def dense_of(self, board, heads, heading, alive, i, frame):
        coarse, hd = FV.features(board, heads, heading, alive, i, frame=frame)
        win = rider_window(board, heads, heading, alive, i, 15).ravel().astype(np.float32)
        parts = [win, [alive.sum() / 17.0], coarse, hd]
        if self.facts:                      # what changes at a leaf and says how much space we keep (18 Nov)
            parts.append(value_features(board, heads.astype(np.int32), alive.copy(), i, BASIC))
        return np.concatenate(parts).astype(np.float32)

    def context(self, k, t, i, drift, lag=None):
        """The context of the root drift turns back: the 10-turn grid's latest (the CNN every 10 turns), or, with lag,
        the one exactly drift + lag turns back (on the grid: per_turn_drift())."""
        c = self.ctx[k]
        if lag is not None:
            return c[min((t - drift - lag) // 10, len(c) - 1), i].astype(np.float32)
        return c[min(max(0, t - drift) // 10, len(c) - 1), i].astype(np.float32)


def per_turn_drift(t, rng):
    """(drift, lag) for a CNN run on every turn (19 Nov): the root drift turns back, drawn from the search's measured
    leaf depths (depths.depth_pmf; Tiago: not 0..DRIFT, which never shows the net a reading as old as a typical leaf's),
    and its context lag 0 or 1 turn older (one CPU core), among the pairs whose context turn t - drift - lag is on
    the stored 10-turn grid; None if none is."""
    p = depth_pmf()
    pairs = [(d, c) for d in range(len(p)) for c in (0, 1) if p[d] > 0 and t - d - c >= 0 and (t - d - c) % 10 == 0]
    if not pairs:
        return None
    w = np.array([p[d] for d, _ in pairs])
    return pairs[int(rng.choice(len(pairs), p=w / w.sum()))]


class Samples(Dataset):
    def __init__(self, games, idx, s, train, siblings=False, per_turn=False):
        self.games, self.idx, self.s, self.train, self.siblings = games, idx, s, train, siblings
        self.per_turn = per_turn

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, n):
        j = self.idx[n]
        rng = np.random.default_rng() if self.train else np.random.default_rng(j)
        drift = int(rng.integers(0, W.DRIFT + 1)) if self.train else 0
        lag = None
        if self.per_turn and self.games.ctx[int(self.s["game"][j])] is not None:
            dl = per_turn_drift(int(self.s["turn"][j]), rng)
            if dl is not None:
                drift, lag = dl
        mirror = bool(rng.integers(0, 2)) if self.train and self.games.body == "sum" else False
        k, t, i = int(self.s["game"][j]), int(self.s["turn"][j]), int(self.s["rider"][j])
        f = self.games.features(k, t, i, drift, mirror) if self.games.body == "sum" else self.games.dense(k, t, i, drift)
        leaf = "leaf" in self.s
        if leaf:                                         # leaf_feats.py: the joint CNN read over our reachable cells
            f = np.concatenate([f, self.s["leaf"][j].astype(np.float32)])
        v = self.s["visits"][j].astype(np.float32)
        if mirror:
            v = v[[0, 2, 1]]
        val = np.append(self.games.values(k, t, i), np.float32(self.s["value"][j]))
        ctx = self.games.context(k, t, i, drift, lag) if self.games.ctx[k] is not None else np.zeros(0, np.float32)
        sib = np.zeros((3, len(f)), np.float32), np.zeros(3, np.float32), np.zeros(3, np.float32)
        if self.siblings and self.s["policy"][j]:
            kids = self.games.children(k, t, i)
            if kids is not None:
                ok = np.array([x is not None for x in kids]) & (self.s["visits"][j] >= SIB_VISITS)
                if ok.sum() >= 2:                        # the root's context for every child, as in a search
                    if self.games.ctx[k] is not None:
                        ctx = self.games.context(k, t, i, 0, lag if lag is not None and drift == 0 else None)
                    if leaf:
                        kids = [None if x is None else np.concatenate([x, self.s["leaf_kids"][j, c].astype(np.float32)])
                                for c, x in enumerate(kids)]
                    sib = (np.stack([x if x is not None else np.zeros(len(f), np.float32) for x in kids]),
                           ok.astype(np.float32), self.s["q"][j].astype(np.float32))
        return (f, v, val, bool(self.s["policy"][j]), ctx, np.float32(self.s["territory"][j]), t) + sib


SIB_VISITS = 30          # a sibling's q is read only from a move searched at least this often


def collate(batch):
    feats, visits, val, policy, ctx, terr, turn, kids, kmask, kq = zip(*batch)
    if feats[0].dtype == np.float32:                    # the u4 body: one dense row a sample
        z = torch.zeros(0)
        return (torch.as_tensor(np.stack(feats)), z, z, torch.as_tensor(np.stack(visits)),
                torch.as_tensor(np.stack(val)), torch.as_tensor(np.array(policy)), torch.as_tensor(np.stack(ctx)),
                torch.as_tensor(np.array(terr)), torch.as_tensor(np.array(turn)),
                torch.as_tensor(np.stack(kids)), torch.as_tensor(np.stack(kmask)), torch.as_tensor(np.stack(kq)))
    lengths = [len(f) for f in feats]
    f = np.concatenate(feats)
    return (torch.as_tensor(f), torch.as_tensor(np.concatenate([[0], np.cumsum(lengths)[:-1]])),
            torch.as_tensor(W.weights(f)), torch.as_tensor(np.stack(visits)), torch.as_tensor(np.stack(val)),
            torch.as_tensor(np.array(policy)), torch.as_tensor(np.stack(ctx)), torch.as_tensor(np.array(terr)),
            torch.as_tensor(np.array(turn)))


class Net(nn.Module):
    def __init__(self, hidden=256, ctx_mean=None, ctx_std=None, body="sum", facts_mean=None, facts_std=None):
        super().__init__()
        c = 0 if ctx_mean is None else len(ctx_mean)
        nf = 0 if facts_mean is None else len(facts_mean)
        self.body = body
        if nf:                                          # buffers only when used: older models load unchanged
            self.register_buffer("facts_mean", torch.as_tensor(facts_mean, dtype=torch.float32))
            self.register_buffer("facts_std", torch.as_tensor(facts_std, dtype=torch.float32))
        else:
            self.facts_mean = self.facts_std = torch.zeros(0)
        if body == "u4":                                # 13-14 Nov shape: 256-128 on the dense input
            self.u4 = nn.Sequential(nn.Linear(15 * 15 * 3 + 1 + FV.COARSE + FV.HEADS + nf + c, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.ReLU())
            self.policy, self.value = nn.Linear(128, 3), nn.Linear(128, len(OUTPUTS))
        else:
            self.first = nn.EmbeddingBag(W.INPUTS, hidden, mode="sum")
            nn.init.normal_(self.first.weight, 0.0, 0.01)
            self.bias = nn.Parameter(torch.zeros(hidden))
            self.l1, self.l2 = nn.Linear(hidden + c, 32), nn.Linear(32, 32)
            self.policy, self.value = nn.Linear(32, 3), nn.Linear(32, len(OUTPUTS))
        self.register_buffer("ctx_mean", torch.as_tensor(ctx_mean if c else np.zeros(0), dtype=torch.float32))
        self.register_buffer("ctx_std", torch.as_tensor(ctx_std if c else np.ones(0), dtype=torch.float32))

    def forward(self, idx, offsets, w, ctx):
        if self.body == "u4":
            nf = len(self.facts_mean)
            if nf:
                idx = torch.cat([idx[:, :-nf], (idx[:, -nf:] - self.facts_mean) / self.facts_std], 1)
            x = torch.cat([idx, (ctx - self.ctx_mean) / self.ctx_std], 1) if len(self.ctx_mean) else idx
            x = self.u4(x)
            return self.policy(x), torch.sigmoid(self.value(x))
        a = torch.relu(self.first(idx, offsets, per_sample_weights=w) + self.bias)
        if len(self.ctx_mean):
            a = torch.cat([a, (ctx - self.ctx_mean) / self.ctx_std], 1)
        x = torch.relu(self.l2(torch.relu(self.l1(a))))
        return self.policy(x), torch.sigmoid(self.value(x))


def evaluate(model, loader, dev, cal):
    """Per output and phase: the net's squared error and calibrated territory's; and the move agreement."""
    model.eval()
    se = np.zeros((len(PHASES), len(OUTPUTS))); se_t = np.zeros_like(se); n = np.zeros(len(PHASES))
    agree = n_p = 0.0
    with torch.no_grad():
        for f, off, w, visits, val, policy, ctx, terr, turn, *_ in loader:
            logits, v = model(f.to(dev), off.to(dev), w.to(dev), ctx.to(dev))
            v = v.cpu().numpy(); val = val.numpy(); terr = terr.numpy(); turn = turn.numpy()
            tv = np.clip(cal[:, 0][None] * terr[:, None] + cal[:, 1][None], 0, 1)
            for p, (lo, hi) in enumerate(PHASES):
                m = (turn >= lo) & (turn < hi)
                se[p] += ((v[m] - val[m]) ** 2).sum(0); se_t[p] += ((tv[m] - val[m]) ** 2).sum(0); n[p] += m.sum()
            pm = policy.bool()
            agree += float((logits.cpu().argmax(1)[pm] == visits[pm].argmax(1)).sum()); n_p += float(pm.sum())
    model.train()
    out = {"policy_agree": agree / max(1, n_p), "samples": int(n.sum())}
    for o, name in enumerate(OUTPUTS):
        out[name] = {"net": float(se[:, o].sum() / n.sum()), "territory": float(se_t[:, o].sum() / n.sum()),
                     "by_phase": {f"{lo}-{hi if hi < 10**6 else ''}": {"net": float(se[p, o] / max(1, n[p])),
                                                                      "territory": float(se_t[p, o] / max(1, n[p])),
                                                                      "n": int(n[p])}
                                  for p, (lo, hi) in enumerate(PHASES)}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--samples", nargs="+", default=[H + "/wbnet/samples.npz"],
                    help="sample files (samples.py's, build_branches.py's), each with its games folder in --games")
    ap.add_argument("--games", nargs="+", default=[H + "/rootcnn/games"])
    ap.add_argument("--leaf-feats", nargs="*", default=[],
                    help="leaf_feats.py's file for each sample file ('-' none: zeros); needs --facts")
    ap.add_argument("--source-shares", type=float, nargs="*", default=[],
                    help="share of each epoch's samples from each source (one per sample file); default: by size")
    ap.add_argument("--context", default="", help="contexts.py's folder: join the root CNN's context")
    ap.add_argument("--ctx-per-turn", action="store_true",
                    help="the context as from a CNN on every turn (per_turn_drift), not every 10 turns")
    ap.add_argument("--only-with-context", default="", help="(smoke) keep only the games with a file in this folder")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-epoch", type=int, default=1_500_000)
    ap.add_argument("--eval", type=int, default=200_000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--body", choices=("sum", "u4"), default="sum", help="sum: the summed whole board; u4: the foveated MLP")
    ap.add_argument("--facts", action="store_true", help="u4: + the leaf's territory facts (agents.mcts.value, BASIC)")
    ap.add_argument("--siblings", type=float, default=0.0,
                    help="u4: weight of the sibling loss: the final-place output's differences between the children of "
                         "a position's moves fitted to the search's q differences (18 Nov: the leaf must rank moves)")
    ap.add_argument("--far-weight", type=float, default=0.005, help="weight of cells beyond 7 of the centre (2026-11-10 best)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log", "a")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    W.FAR_WEIGHT = a.far_weight
    torch.manual_seed(a.seed)
    assert len(a.samples) == len(a.games), "one games folder per sample file"
    parts, ids = [], []
    for sf, gf in zip(a.samples, a.games):                 # several sources: games numbered on, ids as full paths
        with np.load(sf) as d:
            part = {k: d[k] for k in d.files if k != "games"}
            part["game"] = part["game"].astype(np.int64) + len(ids)
            part["source"] = np.full(len(part["game"]), len(parts), np.int8)
            ids += [str(Path(gf) / g) for g in d["games"]]
        parts.append(part)
    if a.leaf_feats:
        assert len(a.leaf_feats) == len(a.samples) and a.facts
        for part, lf in zip(parts, a.leaf_feats):
            n_ = len(part["game"])
            if lf == "-":
                part["leaf"], part["leaf_kids"] = np.zeros((n_, 11), np.float16), np.zeros((n_, 3, 11), np.float16)
            else:
                with np.load(lf) as z:
                    part["leaf"], part["leaf_kids"] = z["feats"], z["kids"]
                assert len(part["leaf"]) == n_, (lf, len(part["leaf"]), n_)
    s = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    s["policy"] = (s["kind"] == 2) | ((s["kind"] == -1) & (s["iterations"] >= 800))
    keep = np.ones(len(s["value"]), bool)
    only = a.only_with_context
    if only:
        have = {p.stem for p in Path(only).glob("*.npz")}
        keep = np.isin(s["game"], [k for k, g in enumerate(ids) if Path(g).name in have])
    t0 = time.time()
    used = sorted(set(s["game"][keep].tolist()))
    remap = np.full(len(ids), -1, np.int64); remap[used] = np.arange(len(used))
    games = Games("/", [ids[k] for k in used], a.context or None, a.body, a.facts)
    s["game"] = remap[s["game"]]
    say(f"{len(used)} games loaded in {time.time() - t0:.0f} s; samples {int(keep.sum())}; context {a.context or 'none'}")
    rng = np.random.default_rng(a.seed)
    split = s["split"]
    tr = np.flatnonzero(keep & (split >= 2))
    va = rng.permutation(np.flatnonzero(keep & (split == 1)))[: a.eval]
    te = rng.permutation(np.flatnonzero(keep & (split == 0)))[: a.eval]
    sub = rng.permutation(tr)[:20_000]
    targets = np.stack([np.append(games.values(int(s["game"][j]), int(s["turn"][j]), int(s["rider"][j])), s["value"][j])
                        for j in sub])
    cal = np.array([np.polyfit(s["territory"][sub], targets[:, o], 1) for o in range(len(OUTPUTS))])
    mean = std = None
    if a.context:
        rows = np.concatenate([c.reshape(-1, c.shape[-1]) for c in games.ctx]).astype(np.float32)
        rows = rows[np.abs(rows).sum(1) > 0]
        mean, std = rows.mean(0), rows.std(0) + 1e-3
    dev = a.device
    fmean = fstd = None
    if a.facts:
        fr = np.stack([np.concatenate([games.dense(int(s["game"][j]), int(s["turn"][j]), int(s["rider"][j]), 0)[-BASIC:],
                                       s["leaf"][j].astype(np.float32) if "leaf" in s else np.zeros(0, np.float32)])
                       for j in sub[:5000]])
        fmean, fstd = fr.mean(0), fr.std(0) + 1e-3
    model = Net(a.hidden, mean, std, a.body, fmean, fstd).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    val_loader = DataLoader(Samples(games, va, s, False, per_turn=a.ctx_per_turn), batch_size=a.batch, num_workers=a.workers, collate_fn=collate)
    best = None
    for epoch in range(a.epochs):
        if a.source_shares:                            # each source its share (with replacement when it is small)
            assert len(a.source_shares) == len(a.samples)
            w = np.array(a.source_shares) / sum(a.source_shares)
            idx = np.concatenate([rng.choice(tr[s["source"][tr] == k], int(round(a.per_epoch * w[k])),
                                             replace=int(round(a.per_epoch * w[k])) > int(np.sum(s["source"][tr] == k)))
                                  for k in range(len(w)) if w[k] > 0])
            idx = rng.permutation(idx)
        else:
            idx = rng.permutation(tr)[: a.per_epoch]
        loader = DataLoader(Samples(games, idx, s, True, a.siblings > 0, per_turn=a.ctx_per_turn), batch_size=a.batch, num_workers=a.workers,
                            collate_fn=collate)
        t0 = time.time()
        for step, (f, off, w, visits, val, policy, ctx, _, _, kids, kmask, kq) in enumerate(loader):
            logits, v = model(f.to(dev), off.to(dev), w.to(dev), ctx.to(dev))
            visits, val, policy = visits.to(dev), val.to(dev), policy.to(dev)
            target = visits / visits.sum(1, keepdim=True).clamp(min=1)
            lp = -(target * torch.log_softmax(logits, 1)).sum(1)
            loss = ((v - val) ** 2).mean() + (lp * policy).sum() / policy.sum().clamp(min=1)
            ls = torch.zeros((), device=dev)
            rows = kmask.sum(1) >= 2
            if a.siblings > 0 and rows.any():
                kids, kmask, kq = kids[rows].to(dev), kmask[rows].to(dev), kq[rows].to(dev)
                B3 = kids.shape[0]
                _, kv = model(kids.view(B3 * 3, -1), off.to(dev), w.to(dev), ctx[rows].to(dev).repeat_interleave(3, 0))
                kv = kv[:, OUTPUTS.index("final_place")].view(B3, 3)
                cnt = kmask.sum(1, keepdim=True)
                dv = kv - (kv * kmask).sum(1, keepdim=True) / cnt          # centred within the position
                dq = kq - (kq * kmask).sum(1, keepdim=True) / cnt
                ls = (((dv - dq) ** 2) * kmask).sum() / kmask.sum()
                loss = loss + a.siblings * ls
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 200 == 0:
                say(f"epoch {epoch} step {step} loss {loss.item():.4f} siblings {ls.item():.5f} "
                    f"{(step + 1) * a.batch / (time.time() - t0):.0f} samples/s")
        r = evaluate(model, val_loader, dev, cal)
        say(f"epoch {epoch} validation: {json.dumps(r)}")
        score = r["place_at_100"]["net"] + r["place_at_300"]["net"] + (1 - r["policy_agree"])
        if best is None or score < best:
            best = score
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt"))
    test = evaluate(model, DataLoader(Samples(games, te, s, False, per_turn=a.ctx_per_turn), batch_size=a.batch, num_workers=a.workers,
                                      collate_fn=collate), dev, cal)
    say(f"test: {json.dumps(test)}")
    json.dump({"test": test, "calibration": cal.tolist(), "args": vars(a)}, open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
