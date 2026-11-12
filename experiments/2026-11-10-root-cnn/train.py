"""The territory forecast (owner map at several horizons, all riders at once) at one resolution. The root CNN's copy of
../2026-11-08-territory-forecast/p1train.py, with two measurement fixes: the territory baseline is scored on the same
validation positions (--val-positions, default 2000), and the logged training loss is the mean since the last check.
--struct-loss adds, per rider and cell, the exact structure labels of labels.py (door of its territory and the
opening's width, one-cell plug and the cells it cuts off), computed on the fly; validation stays ownership only.
--cut-loss adds, per rider, cell and 10/30/100 turns ahead, the cuts that happened in the game (labels.cut: the cells
of its territory the rider will have lost, and the line that took them), also on the fly and for training only.
--race-loss adds, per rider, its choke cells and who steps onto each first (labels.race), the same way.
The yes/no outputs of the cut and race heads (lost, line, choke) start at how often each is yes in the training
positions, not at one half: almost every cell is no, and a head that starts at one half spends its first updates
learning only that.
Every check's weights are kept in checks/; --patience 0 lets a run go on to its cap whatever the validation loss does,
and a file STOP in the run's folder ends it early (it still scores the test games).
--workers N builds the training batches (inputs, targets, labels) in N processes ahead of the GPU; the batches, their
order and the augmentation are the same as with 0, where the training process builds each one itself.

    python train.py DATA_DIR --res 32 --out runs/r32 [--minutes 40] [--every 20] [--threads 8]

Model: one conv net shared by every rider (rider-symmetric), circular padding (torus), the board's own frame.
Per rider: my/others' Voronoi, ties, unreached, trails, my trail, my head, others' heads, my/others' next cells,
alive/17, each pooled to res x res. A second small net gives "nobody". Logits are a correction on log(current
Voronoi share), zero-initialised, so the untrained model IS the current Voronoi map. Softmax over the living
riders + nobody per block and horizon; target = each block's share at t+h (10, 30, 100, 300) and the end
(cells filled after t, by whom). Split by seed: % 10 == 0 test, == 1 validation (early stop), else train.
Writes model.pt, eval.json (test-set predictions summarised by score in p1score.py), log.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 128
HORIZONS = (10, 30, 100, 300, "end")
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])


def load(data_dir, every):
    samples = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        d = np.load(p)
        vor, laid, who, heads, heading, alive = (d[k] for k in ("vor", "laid", "who", "heads", "heading", "alive"))
        T = heads.shape[0] - 1
        R = alive.shape[1]
        seed = int(d["seed"])
        split = "test" if seed % 10 == 0 else "val" if seed % 10 == 1 else "train"
        final = d["final"]
        for t in range(0, T + 1, every):
            al = alive[t]
            if al.sum() < 2:
                break
            owner = vor[t // 10]
            trail = np.where((laid >= 0) & (laid <= t), who, -1).astype(np.int8)
            tg = np.empty((len(HORIZONS), N, N), np.int8)
            for k, h in enumerate(HORIZONS):
                if h == "end":
                    tg[k] = np.where(laid > t, who, R)
                else:
                    th = min(t + h, T)
                    o = vor[th // 10].astype(np.int16)
                    ok = (o >= 0) & alive[th][np.clip(o, 0, R - 1)]
                    tg[k] = np.where(ok, o, R)
            cells = np.array([(owner == i).sum() for i in range(R)])
            later = {}
            for k in (10, 30):
                if t + k <= T:
                    o = vor[(t + k) // 10]
                    later[k] = np.array([(o == i).sum() if alive[t + k][i] else 0 for i in range(R)])
            prev = np.array([(vor[t // 10 - 1] == i).sum() for i in range(R)]) if t >= 10 else cells
            samples.append(dict(split=split, source=str(d["source"]), seed=seed, t=t, owner=owner, trail=trail,
                                game=(laid, heads, alive),                      # the game's own arrays, not copies
                                heads=heads[t].astype(np.int64), heading=heading[t].astype(np.int64), alive=al,
                                target=tg, final=final, cells=cells, prev=prev, later=later))
    return samples


def batch_tensors(batch, res):
    """Inputs (B, R, C, r, r), nobody inputs (B, Cn, r, r), base logits (B, R+1, r, r), targets (B, R+1, H, r, r),
    alive (B, R)."""
    f = N // res
    B = len(batch)
    R = batch[0]["alive"].shape[0]
    owner = torch.from_numpy(np.stack([s["owner"] for s in batch]).astype(np.int64)) + 2       # 0 none, 1 tie, 2+ rider
    trail = torch.from_numpy(np.stack([s["trail"] for s in batch]).astype(np.int64)) + 1       # 0 free, 1+ rider
    alive = torch.from_numpy(np.stack([s["alive"] for s in batch]))
    pool = lambda x: F.avg_pool2d(x, f)                                                          # noqa: E731
    v = pool(F.one_hot(owner, R + 2).permute(0, 3, 1, 2).float())                                 # (B, R+2, r, r)
    tr = pool(F.one_hot(trail, R + 1).permute(0, 3, 1, 2).float())
    head = torch.zeros(B, R, N, N)
    nxt = torch.zeros(B, R, N, N)
    for b, s in enumerate(batch):
        for i in np.flatnonzero(s["alive"]):
            r, c = s["heads"][i]
            head[b, i, r, c] = 1
            for turn in (0, -1, 1):
                h = (s["heading"][i] + turn) % 4
                rr, cc = (r + DR[h]) % N, (c + DC[h]) % N
                if s["trail"][rr, cc] < 0:
                    nxt[b, i, rr, cc] = 1
    head = pool(head) * f * f
    nxt = pool(nxt) * f * f
    my_v = v[:, 2:]
    my_tr = tr[:, 1:]
    trails = 1 - tr[:, :1]
    al = alive.float()[:, :, None, None]
    frac = (alive.sum(1).float() / 17)[:, None, None, None].expand(B, 1, res, res)
    rider = lambda x: x[:, None].expand(B, R, *x.shape[1:])                                      # noqa: E731
    x = torch.stack([my_v, my_v.sum(1, keepdim=True) - my_v, rider(v[:, 1:2])[:, :, 0], rider(v[:, 0:1])[:, :, 0],
                     rider(trails)[:, :, 0], my_tr, head, head.sum(1, keepdim=True) - head, nxt,
                     nxt.sum(1, keepdim=True) - nxt, rider(frac)[:, :, 0]], 2) * al[:, :, None]
    xn = torch.cat([v[:, 0:1], v[:, 1:2], trails, head.sum(1, keepdim=True), nxt.sum(1, keepdim=True),
                    my_v.sum(1, keepdim=True), frac], 1)
    base = torch.log(torch.cat([my_v, v[:, 0:1] + v[:, 1:2]], 1) + 1e-3)
    tg = torch.from_numpy(np.stack([s["target"] for s in batch]).astype(np.int64))              # (B, H, N, N)
    tgt = pool(F.one_hot(tg, R + 1).permute(0, 4, 1, 2, 3).flatten(1, 2).float()).view(B, R + 1, len(HORIZONS), res, res)
    return x, xn, base, tgt, alive


def dilations(res, depth=8):
    ds, d = [], 1
    while len(ds) < depth:
        ds.append(d)
        d = d * 2 if d * 2 <= res // 4 else 1
    return ds


class Trunk(nn.Module):
    def __init__(self, cin, cout, res, width):
        super().__init__()
        self.stem = nn.Conv2d(cin, width, 3, padding=1, padding_mode="circular")
        self.layers = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d, padding_mode="circular")
                                    for d in dilations(res))
        self.head = nn.Conv2d(width, cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = F.relu(self.stem(x))
        for layer in self.layers:
            h = h + F.relu(layer(h))
        return self.head(h)


STRUCT = 0.0         # --struct-loss: weight of the structure labels (doors, plugs); 0 = the ownership net alone
SC = 4                # structure channels per rider: door, log width, plug, log cut
CUT = 0.0            # --cut-loss: weight of the cut labels (cells lost, the line that took them); 0 = none
CUT_K = (10, 30, 100)  # turns ahead at which the cut labels are read; two channels per rider each: lost, line
CC = 2 * len(CUT_K)
CUT_WEIGHT = 1.0     # --cut-weight: how many times a lost or line cell counts in the cut loss (they are rare)
RACE = 0.0           # --race-loss: weight of the race labels (choke cells, who gets to them first); 0 = none
RC = 4                # race channels per rider: choke, another rider first or tied, its moves there, the rider's own
TOTALS = False        # --totals: two more rider channels, its own and the opponents' mean board share


def with_totals(x, alive):
    """x plus, per rider, its total Voronoi share of the board and the living opponents' mean, as flat channels."""
    if not TOTALS:
        return x
    B, R, C, r, _ = x.shape
    mine = x[:, :, 0].mean((-2, -1))                                        # (B, R)
    al = alive.float()
    others = (mine.sum(1, keepdim=True) - mine) / (al.sum(1, keepdim=True) - 1).clamp(min=1)
    extra = torch.stack([mine, others], 2)[:, :, :, None, None].expand(B, R, 2, r, r) * al[:, :, None, None, None]
    return torch.cat([x, extra], 2)


class Forecast(nn.Module):
    def __init__(self, res, width=32):
        super().__init__()
        self.register_buffer("labels", torch.tensor([bool(STRUCT), bool(CUT), bool(RACE)]))   # saved with the net
        self.rider = Trunk(11 + 2 * TOTALS, len(HORIZONS) + sum(self.channels()), res, width)
        self.nobody = Trunk(7, len(HORIZONS), res, width // 2)

    def channels(self):
        """Output channels of each label head, in the order they follow the horizons (0 for a head it lacks)."""
        return [n * on for n, on in zip((SC, CC, RC), self.labels.tolist())]

    def forward(self, x, xn, base, alive):
        x = with_totals(x, alive)
        B, R, C, r, _ = x.shape
        lr = self.rider(x.flatten(0, 1)).view(B, R, -1, r, r)
        H = len(HORIZONS)                                             # the label heads are read after a forward
        ends = np.cumsum([H] + self.channels())
        self.struct, self.cut, self.race = (lr[:, :, a:b] if b > a else None for a, b in zip(ends, ends[1:]))
        lr = lr[:, :, :len(HORIZONS)]
        ln = self.nobody(xn).view(B, 1, -1, r, r)
        logits = torch.cat([lr, ln], 1) + base[:, :, None]
        mask = torch.cat([alive, torch.ones(B, 1, dtype=torch.bool, device=alive.device)], 1)[:, :, None, None, None]
        return logits.masked_fill(~mask, -1e9)                                                  # (B, R+1, H, r, r)


def heads_of(state):
    """Set STRUCT, CUT and RACE to the label heads a saved net was trained with. Nets saved before the heads were
    stored had none or the structure head, told by their output channels; the state is completed for loading."""
    global STRUCT, CUT, RACE
    if "labels" not in state:
        extra = state["rider.head.weight"].shape[0] - len(HORIZONS)
        assert extra in (0, SC), extra
        state["labels"] = torch.tensor([extra == SC, False, False])
    STRUCT, CUT, RACE = (float(v) for v in state["labels"].tolist())


def struct_targets(batch):
    """(B, R, SC, N, N): per living rider, door cells of its territory and log2(1 + width) / 8, plug cells and
    log2(1 + cells cut off) / 14 (both ~0..1)."""
    from labels import doors, plugs
    R = batch[0]["alive"].shape[0]
    out = np.zeros((len(batch), R, SC, N, N), np.float32)
    for b, s in enumerate(batch):
        board = (s["trail"] >= 0).astype(np.uint8)
        owner = s["owner"].astype(np.int64)
        for i in np.flatnonzero(s["alive"]):
            w = doors(owner, board, i)
            c = plugs(board, np.asarray(s["heads"][i], np.int64))
            out[b, i, 0] = w > 0
            out[b, i, 1] = np.log2(1 + w) / 8
            out[b, i, 2] = c > 0
            out[b, i, 3] = np.log2(1 + c) / 14
    return torch.from_numpy(out)


def struct_loss(pred, tgt, alive):
    """Binary cross-entropy for door and plug cells, squared error for width and cut on the cells that are doors and
    plugs; living riders only."""
    al = alive[:, :, None, None].float()
    loss = 0.0
    for k in (0, 2):
        bce = F.binary_cross_entropy_with_logits(pred[:, :, k], tgt[:, :, k], reduction="none")
        pos = tgt[:, :, k]
        loss = loss + (bce * al).sum() / (al.sum() * pred.shape[-1] * pred.shape[-2])
        loss = loss + (((pred[:, :, k + 1] - tgt[:, :, k + 1]) ** 2) * pos * al).sum() / (pos * al).sum().clamp(min=1)
    return loss


def cut_targets(batch):
    """(B, R, CC, N, N) and (B, R, len(CUT_K)). Per rider alive now, k turns on (the game's last turn if it ends
    sooner, the rider's last living turn if it dies sooner): the cells of its territory it will have lost and the
    line that took them, channels lost, line per k. The second array marks the riders that have a label."""
    from labels import cut
    R = batch[0]["alive"].shape[0]
    out = np.zeros((len(batch), R, CC, N, N), np.float32)
    valid = np.zeros((len(batch), R, len(CUT_K)), np.bool_)
    for b, s in enumerate(batch):
        laid, heads, alive = s["game"]
        t = s["t"]
        for j, k in enumerate(CUT_K):
            end = min(t + k, len(heads) - 1)
            for i in np.flatnonzero(s["alive"]):
                u = end if alive[end, i] else t + int(np.argmin(alive[t:end + 1, i])) - 1
                lost, line = cut(laid, t, u, heads[t, i].astype(np.int64), heads[u, i].astype(np.int64),
                                 s["owner"] == i)
                out[b, i, 2 * j], out[b, i, 2 * j + 1] = lost, line
                valid[b, i, j] = True
    return torch.from_numpy(out), torch.from_numpy(valid)


def cut_loss(pred, tgt, valid):
    """Binary cross-entropy on lost and line cells: a mean over cells and labelled riders, summed over lost and line,
    averaged over the turns ahead (2 ln 2 for the untrained head). A lost or line cell counts CUT_WEIGHT times."""
    B, R, _, r, _ = pred.shape
    bce = F.binary_cross_entropy_with_logits(pred, tgt, reduction="none", pos_weight=torch.tensor(
        CUT_WEIGHT, device=pred.device)).view(B, R, len(CUT_K), 2, r, r)
    v = valid[:, :, :, None, None, None].float()
    return (bce * v).sum() / (v.sum().clamp(min=1) * r * r)


def race_targets(batch):
    """(B, R, RC, N, N): per living rider, its choke cells; whether another rider can step onto the cell first or
    at the same turn; log2(1 + moves) / 8 of the nearest other rider (1 past 255 moves or if none can) and of the
    rider itself."""
    from labels import race
    R = batch[0]["alive"].shape[0]
    out = np.zeros((len(batch), R, RC, N, N), np.float32)
    for b, s in enumerate(batch):
        board = (s["trail"] >= 0).astype(np.uint8)
        living = np.flatnonzero(s["alive"])
        for i in living:
            choke, mine, theirs = race(board, s["heads"][i], s["heads"][living[living != i]])
            out[b, i, 0] = choke
            out[b, i, 1] = choke & (theirs > 0) & (theirs <= mine)
            out[b, i, 2] = np.where(theirs > 0, np.minimum(np.log2(1.0 + np.maximum(theirs, 0)) / 8, 1), 1)
            out[b, i, 3] = np.minimum(np.log2(1.0 + np.maximum(mine, 0)) / 8, 1)
    return torch.from_numpy(out)


def race_loss(pred, tgt, alive):
    """Binary cross-entropy for choke cells over the board; on the choke cells, cross-entropy for who is first and
    squared error for the two move counts; living riders only."""
    al = alive[:, :, None, None].float()
    pos = tgt[:, :, 0] * al
    n = pos.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(pred[:, :, :2], tgt[:, :, :2], reduction="none")
    loss = (bce[:, :, 0] * al).sum() / (al.sum().clamp(min=1) * pred.shape[-1] * pred.shape[-2])
    loss = loss + (bce[:, :, 1] * pos).sum() / n
    return loss + (((pred[:, :, 2:] - tgt[:, :, 2:]) ** 2).sum(2) * pos).sum() / n


def start_at_base_rates(model, samples, count=200):
    """Set the bias of the cut head's outputs and of the race head's choke output so that the untrained net answers
    with each one's frequency over `count` of the samples (labelled riders' cells). Returns the frequencies."""
    picked = [samples[j] for j in np.linspace(0, len(samples) - 1, min(count, len(samples))).astype(int)]
    ends = np.cumsum([len(HORIZONS)] + model.channels())
    rates = {}
    with torch.no_grad():
        if model.labels[1]:
            yes, riders = torch.zeros(CC), torch.zeros(CC)
            for s in picked:
                tgt, valid = cut_targets([s])
                yes += (tgt[0] * valid[0].repeat_interleave(2, 1)[:, :, None, None]).sum((0, 2, 3))
                riders += valid[0].repeat_interleave(2, 1).sum(0)
            rates["cuts"] = (yes / (riders * N * N).clamp(min=1)).clamp(1e-6, 0.5)
            model.rider.head.bias[ends[1]:ends[2]] = torch.logit(rates["cuts"])
        if model.labels[2]:
            yes, riders = 0.0, 0
            for s in picked:
                yes += float(race_targets([s])[0, :, 0].sum())
                riders += int(s["alive"].sum())
            rates["choke"] = torch.tensor(yes / max(1, riders * N * N)).clamp(1e-6, 0.5)
            model.rider.head.bias[ends[2]] = torch.logit(rates["choke"])
    return rates


def augment(x, xn, base, tgt, *more):
    k = int(np.random.randint(4))
    flip = bool(np.random.randint(2))
    sr, sc = (int(v) for v in np.random.randint(x.shape[-1], size=2))
    out = []
    for a in (x, xn, base, tgt, *more):
        a = torch.rot90(a, k, (-2, -1))
        if flip:
            a = torch.flip(a, (-1,))
        out.append(torch.roll(a, (sr, sc), (-2, -1)))
    return out


DEVICE = "cpu"
COUNT_LOSS = 0.0      # --count-loss: weight of the rider-totals term


def prepare(batch, res, labels=False):
    """Everything loss_of needs of a batch, on the CPU: batch_tensors, then the structure, cut (targets, valid) and
    race targets, None for those not asked for."""
    st = struct_targets(batch) if labels and STRUCT else None
    ct, valid = cut_targets(batch) if labels and CUT else (None, None)
    rt = race_targets(batch) if labels and RACE else None
    return (*batch_tensors(batch, res), st, ct, valid, rt)


class Batches(torch.utils.data.Dataset):
    """The training batches of one pass, prepared with labels: item i is the batch of the i-th `size` samples of
    `order`."""

    def __init__(self, samples, order, size, res):
        self.samples, self.order, self.size, self.res = samples, order, size, res

    def __len__(self):
        return -(-len(self.order) // self.size)

    def __getitem__(self, i):
        return prepare([self.samples[j] for j in self.order[i * self.size:(i + 1) * self.size]], self.res, labels=True)


def one_thread(_):
    torch.set_num_threads(1)


def as_is(prepared):
    return prepared                       # the loader's own collation would turn the tuple into a list


def ahead(batches, workers):
    """The batches in order, built by `workers` processes ahead of their use (0: built here as each is asked for)."""
    if not workers:
        return (batches[i] for i in range(len(batches)))
    return iter(torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False, num_workers=workers,
                                            prefetch_factor=2, worker_init_fn=one_thread, collate_fn=as_is))


def loss_of(model, batch, res, aug=False, labels=False):
    """The ownership loss (validation's); with labels, plus the weighted losses of the label heads the net has
    (training's). `batch`: samples, or what prepare made of them."""
    if isinstance(batch, list):
        batch = prepare(batch, res, labels)
    x, xn, base, tgt, alive, st, ct, valid, rt = (None if t is None else t.to(DEVICE) for t in batch)
    if aug:
        maps = [m for m in (st, ct, rt) if m is not None]
        x, xn, base, tgt, *maps = augment(x, xn, base, tgt, *maps)
        rt = maps.pop() if rt is not None else None
        ct = maps.pop() if ct is not None else None
        st = maps.pop() if st is not None else None
    logits = model(x, xn, base, alive)
    loss = -(tgt * F.log_softmax(logits, 1)).sum(1).mean()
    if COUNT_LOSS:                       # each rider's predicted total share of the board against its true one
        p = F.softmax(logits, 1)[:, :-1]
        loss = loss + COUNT_LOSS * ((p.mean((-2, -1)) - tgt[:, :-1].mean((-2, -1))) ** 2).sum((1, 2)).mean() * 100
    if st is not None:
        loss = loss + STRUCT * struct_loss(model.struct, st, alive)
    if ct is not None:
        loss = loss + CUT * cut_loss(model.cut, ct, valid)
    if rt is not None:
        loss = loss + RACE * race_loss(model.race, rt, alive)
    return loss, logits


def checked(out, step, state, vl, best, bad):
    """One validation check: its weights are kept (checks/step_N.pt), the best so far are model.pt. The validation
    loss is ownership only, so a label head may still be learning at a check that is not the best: any check can be
    scored afterwards. Gives the best loss and the checks in a row without a better one."""
    (out / "checks").mkdir(exist_ok=True)
    torch.save(state, out / "checks" / f"step_{step}.pt")
    if vl < best - 1e-4:
        torch.save(state, out / "model.pt")
        return vl, 0
    return best, bad + 1


def over(out, elapsed, minutes, bad, patience):
    """A run ends at its cap, after `patience` checks in a row without a better validation loss (0: never for
    that), or when a file STOP is put in its folder; it then scores the test games with model.pt as always."""
    return elapsed > minutes * 60 or (patience > 0 and bad >= patience) or (out / "STOP").exists()


def seeded(seed):
    """Everything a run draws at random follows `seed`: the net's first weights, the batch order, the augmentation."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0, help="processes building the training batches ahead")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per update (batch x accum = positions per update)")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--init", help="start from these weights (model.pt of an earlier run at the same resolution)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--totals", action="store_true", help="give each rider its own and the opponents' board share")
    ap.add_argument("--val-positions", type=int, default=2000, help="validation positions scored at each check")
    ap.add_argument("--struct-loss", type=float, default=0.0, help="weight of the structure labels (doors, plugs)")
    ap.add_argument("--cut-loss", type=float, default=0.0, help="weight of the cut labels (cells lost, the line)")
    ap.add_argument("--cut-weight", type=float, default=1.0, help="times a lost or line cell counts in the cut loss")
    ap.add_argument("--race-loss", type=float, default=0.0, help="weight of the race labels (choke cells, who is first)")
    ap.add_argument("--count-loss", type=float, default=0.0, help="weight of a loss on each rider's total share")
    ap.add_argument("--patience", type=int, default=3,
                    help="checks in a row without a better validation loss that end the run (0: only the cap or STOP)")
    ap.add_argument("--seed", type=int, default=0, help="the net's first weights, the batch order, the augmentation")
    a = ap.parse_args()
    global DEVICE, TOTALS, COUNT_LOSS, STRUCT, CUT, RACE, CUT_WEIGHT
    CUT_WEIGHT = a.cut_weight
    DEVICE, TOTALS, COUNT_LOSS, STRUCT, CUT = a.device, a.totals, a.count_loss, a.struct_loss, a.cut_loss
    RACE = a.race_loss
    torch.set_num_threads(a.threads)
    seeded(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log", "a")
    say = lambda *m: (print(*m, file=log, flush=True), print(*m, file=sys.stderr, flush=True))  # noqa: E731
    t0 = time.time()
    data = load(a.data, a.every)
    by = {k: [s for s in data if s["split"] == k] for k in ("train", "val", "test")}
    say(f"res {a.res} samples " + " ".join(f"{k} {len(v)}" for k, v in by.items()) + f" load {time.time() - t0:.0f}s")
    model = Forecast(a.res, a.width).to(DEVICE)
    val = by["val"][:: max(1, len(by["val"]) // a.val_positions)]
    if True:                                    # the heads start at zero: a fresh net's forecast is today's territory
        model.eval()
        with torch.no_grad():
            vor = np.mean([loss_of(model, val[i:i + a.batch], a.res)[0].item() for i in range(0, len(val), a.batch)])
        model.train()
        say(f"territory (current Voronoi) val loss {vor:.4f} on {len(val)} positions")
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=DEVICE))
        say(f"started from {a.init}")
    else:
        for name, r in start_at_base_rates(model, by["train"]).items():
            say(f"{name} start at their frequency: " + " ".join(f"{v:.6f}" for v in r.flatten().tolist()))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    def val_loss():
        model.eval()
        with torch.no_grad():
            ls = [loss_of(model, val[i:i + a.batch], a.res)[0].item() for i in range(0, len(val), a.batch)]
        model.train()
        return float(np.mean(ls))

    def val_struct():
        """The label heads' losses on 400 validation positions (the untrained heads' at the start: their baseline)."""
        if not (STRUCT or CUT or RACE):
            return ""
        model.eval()
        ls, lc, lrace = [], [], []
        with torch.no_grad():
            vs = val[:400]
            for i in range(0, len(vs), a.batch):
                batch = vs[i:i + a.batch]
                x, xn, base, _, alive = (t.to(DEVICE) for t in batch_tensors(batch, a.res))
                model(x, xn, base, alive)
                if STRUCT:
                    ls.append(struct_loss(model.struct, struct_targets(batch).to(DEVICE), alive).item())
                if CUT:
                    lc.append(cut_loss(model.cut, *(t.to(DEVICE) for t in cut_targets(batch))).item())
                if RACE:
                    lrace.append(race_loss(model.race, race_targets(batch).to(DEVICE), alive).item())
        model.train()
        return ((f" structure {np.mean(ls):.4f}" if STRUCT else "") + (f" cuts {np.mean(lc):.4f}" if CUT else "")
                + (f" race {np.mean(lrace):.4f}" if RACE else ""))

    best = val_loss()
    say(f"start val loss {best:.4f}{val_struct()}")
    torch.save(model.state_dict(), out / "model.pt")
    start, step, epoch, bad, micro = time.time(), 0, 0, 0, 0
    opt.zero_grad()
    run_loss, run_n = 0.0, 0
    while not over(out, time.time() - start, a.minutes, bad, a.patience):
        order = np.random.permutation(len(by["train"]))
        chunk = max(1, len(order) // 4)                                  # validate 4 times per epoch
        for q in range(0, len(order), chunk):
            for ready in ahead(Batches(by["train"], order[q:q + chunk], a.batch, a.res), a.workers):
                loss, _ = loss_of(model, ready, a.res, aug=True)
                (loss / a.accum).backward()
                run_loss, run_n = run_loss + loss.item(), run_n + 1
                micro += 1
                if micro % a.accum == 0:
                    opt.step()
                    opt.zero_grad()
                    step += 1
                if over(out, time.time() - start, a.minutes, 0, 0):
                    break
            vl = val_loss()
            say(f"epoch {epoch} step {step} {time.time() - start:.0f}s train (mean of the last {run_n} batches) {run_loss / max(1, run_n):.4f} val {vl:.4f}{val_struct()}")
            run_loss, run_n = 0.0, 0
            best, bad = checked(out, step, model.state_dict(), vl, best, bad)
            if over(out, time.time() - start, a.minutes, bad, a.patience):
                break
        epoch += 1
    model.load_state_dict(torch.load(out / "model.pt", map_location=DEVICE))
    model.eval()
    # test-set predictions: predicted cells per rider per horizon (and map-weighted current Voronoi)
    rows = []
    f2 = (N // a.res) ** 2
    with torch.no_grad():
        for i in range(0, len(by["test"]), a.batch):
            batch = by["test"][i:i + a.batch]
            x, xn, base, tgt, alive = batch_tensors(batch, a.res)
            p = F.softmax(model(*(t.to(DEVICE) for t in (x, xn, base, alive))), 1).cpu()   # (B, R+1, H, r, r)
            mine = x[:, :, 0]                                              # current Voronoi share per block
            mass = (p[:, :-1].sum((-2, -1)) * f2).numpy()                  # (B, R, H)
            weighted = (torch.minimum(p[:, :-1], mine[:, :, None]).sum((-2, -1)) * f2).numpy()
            truth = (tgt[:, :-1].sum((-2, -1)) * f2).numpy()
            for b, s in enumerate(batch):
                rows.append(dict(source=s["source"], seed=s["seed"], t=s["t"], alive=s["alive"].tolist(),
                                 final=s["final"].tolist(), cells=s["cells"].tolist(), prev=s["prev"].tolist(),
                                 later={str(k): v.tolist() for k, v in s["later"].items()},
                                 mass=mass[b].tolist(), weighted=weighted[b].tolist(), truth=truth[b].tolist()))
    # cost: one forecast for a whole position (all riders), one thread, batch 1
    torch.set_num_threads(1)
    model = model.cpu()
    x, xn, base, _, alive = batch_tensors(by["test"][:1], a.res)
    with torch.no_grad():
        for _ in range(3):
            model(x, xn, base, alive)
        t1 = time.perf_counter()
        for _ in range(10):
            model(x, xn, base, alive)
        ms = (time.perf_counter() - t1) / 10 * 1000
    say(f"best val {best:.4f}; forward, one position (17 riders), one thread: {ms:.2f} ms")
    json.dump(dict(res=a.res, best_val=best, ms_per_position=ms, horizons=[str(h) for h in HORIZONS], rows=rows),
              open(out / "eval.json", "w"))


if __name__ == "__main__":
    main()
