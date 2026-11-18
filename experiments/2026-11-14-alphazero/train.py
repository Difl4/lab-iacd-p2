"""The pilot's trainer, running beside self-play: reads every stored game in DIRS (new ones as they appear), keeps
the last --window games, trains policy (cross-entropy on the root visits of full searches only) and value (squared error on the rider's
place among the riders alive at that turn, game.places on the final death turns) on random (game, turn, active
rider) rows with left-right mirroring, and publishes the weights to NET (atomically; self-play reloads them) every
--publish steps, keeping a copy of each in OUT/nets/ for gating. It never runs ahead of the data: at most --reuse
samples trained per sample generated.

    python train.py OUT NET DIR [DIR ...] --channels 32 --blocks 4
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import game as G
from net import AZNet, FUT, frames, make_net


def policy_target(g, t, i, a):
    """Visits, or (--policy-target q, the 14-15 Nov value-weighted targets) softmax((q - max q) / tau) over the moves
    with at least --min-visits visits, falling back to visits when fewer than two moves qualify."""
    v = g["visits"][t, i].astype(np.float64)
    if a is None or a.policy_target == "visits" or "q" not in g:
        return v / max(1.0, v.sum())
    q = g["q"][t, i]
    ok = (v >= a.min_visits) & np.isfinite(q)
    if ok.sum() < 2:
        return v / max(1.0, v.sum())
    z = np.where(ok, (q - q[ok].max()) / a.tau, -np.inf)
    e = np.exp(z)
    return e / e.sum()


def ownership(g):
    """Final owner of every board cell (n*n int8): the rider whose trail covers it (its head there on some turn),
    else the sealed rider whose region holds it at the end (it would fill it), else -1 (nobody). The game's last
    moves (after the last stored turn) are not seen."""
    n = int(g["size"])
    own = np.full(n * n, -1, np.int8)
    t, j = np.nonzero(g["alive"])
    own[g["heads"][t, j, 0].astype(np.int64) * n + g["heads"][t, j, 1]] = j
    free = np.unpackbits(g["bits"][-1])[: n * n] == 0
    for j in np.flatnonzero(g["alive"][-1] & g["sealed"][-1]):
        r, c = int(g["heads"][-1, j, 0]), int(g["heads"][-1, j, 1])
        stack = [(r, c)]
        while stack:
            r, c = stack.pop()
            for nr, nc in (((r - 1) % n, c), ((r + 1) % n, c), (r, (c - 1) % n), (r, (c + 1) % n)):
                k = nr * n + nc
                if free[k] and own[k] < 0:
                    own[k] = j; stack.append((nr, nc))
    return own


class Buffer:
    def __init__(self, dirs, window, min_seed=0):
        self.dirs, self.window, self.seen, self.games, self.total_rows = [Path(d) for d in dirs], window, set(), [], 0
        self.min_seed = min_seed                   # only games whose seed (file name) is at least this

    def refresh(self):
        new = []
        for d in self.dirs:
            for f in d.glob("*.npz"):
                if f not in self.seen:
                    self.seen.add(f)
                    if int(f.stem) >= self.min_seed:
                        new.append(f)
        for f in sorted(new, key=os.path.getmtime):
            try:
                d = np.load(f)
                g = {k: d[k] for k in ("bits", "heads", "heading", "alive", "sealed", "visits", "death", "size")}
                g["full"] = d["full"] if "full" in d else np.ones(len(g["bits"]), np.bool_)
                if "q" in d:
                    g["q"], g["rootq"] = d["q"], d["rootq"]
            except Exception as e:                 # a file still being written: retry later
                self.seen.discard(f); print("skip", f, e, flush=True); continue
            act = g["alive"] & ~g["sealed"]
            g["rows"] = np.argwhere(act)            # (turn, rider)
            g["own"] = ownership(g)
            self.total_rows += len(g["rows"])
            T = len(g["bits"])
            g["value"] = np.stack([G.places(g["death"], g["alive"][t]) for t in range(T)]).astype(np.float32)
            if "rootq" in g:                       # the search's own value, on the target's scale (place among the living)
                R = g["alive"].shape[1]
                dead = (~g["alive"]).sum(1)[:, None]; nal = g["alive"].sum(1)[:, None]
                g["searchv"] = ((g["rootq"] * (R - 1) - dead) / np.maximum(1, nal - 1)).astype(np.float32)
            self.games.append(g)
        self.games = self.games[-self.window:]
        return len(new)

    def sample(self, B, rng):
        sizes = np.array([len(g["rows"]) for g in self.games])
        gi = rng.choice(len(self.games), B, p=sizes / sizes.sum())
        out = []
        for k in gi:
            g = self.games[k]
            t, i = g["rows"][rng.integers(len(g["rows"]))]
            out.append((g, int(t), int(i)))
        return out


def rpo_target(prior, q, n, fallback, c, iters=40):
    """Grill et al. 2020 (MCTS as regularized policy optimization): the policy maximising q.pi - lambda_N KL(prior, pi),
    pi(a) = lambda_N prior(a) / (alpha - q(a)), alpha by bisection so that pi sums to 1, lambda_N =
    c * sqrt(sum N) / (moves + sum N). Moves without a search value (unvisited or illegal) get 0; a row with fewer
    than two valued moves keeps `fallback` (its visit distribution)."""
    ok = torch.isfinite(q) & (n > 0)
    k = ok.sum(1)
    use = k >= 2
    p = torch.where(ok, prior, torch.zeros_like(prior))
    p = p / p.sum(1, keepdim=True).clamp(min=1e-9)
    qz = torch.where(ok, q, torch.full_like(q, -1e9))
    N = n.sum(1)
    lam = c * torch.sqrt(N) / (k.float() + N).clamp(min=1)
    lo = (qz + lam[:, None] * p).amax(1)
    hi = qz.amax(1) + lam
    for _ in range(iters):
        mid = (lo + hi) / 2
        pi = torch.where(ok, lam[:, None] * p / (mid[:, None] - qz).clamp(min=1e-12), torch.zeros_like(p))
        big = pi.sum(1) > 1
        lo = torch.where(big, mid, lo); hi = torch.where(big, hi, mid)
    pi = torch.where(ok, lam[:, None] * p / (hi[:, None] - qz).clamp(min=1e-12), torch.zeros_like(p))
    pi = pi / pi.sum(1, keepdim=True).clamp(min=1e-12)
    return torch.where(use[:, None], pi, fallback)


def to_batch(items, dev, rng, a=None, own=False, fut=False):
    n = int(items[0][0]["size"])
    boards = np.stack([np.unpackbits(g["bits"][t])[: n * n].reshape(n, n) for g, t, _ in items])
    T = lambda a, dt=None: torch.as_tensor(np.stack(a), device=dev) if dt is None else torch.as_tensor(np.stack(a).astype(dt), device=dev)   # noqa: E731
    heads = T([g["heads"][t] for g, t, _ in items]); heading = T([g["heading"][t] for g, t, _ in items], np.int64)
    alive = T([g["alive"][t] for g, t, _ in items])
    leaf = torch.arange(len(items), device=dev); rider = torch.as_tensor([i for _, _, i in items], device=dev)
    x, idx = frames(torch.as_tensor(boards, device=dev), heads, heading, alive, leaf, rider)
    pol = np.stack([policy_target(g, t, i, a) for g, t, i in items]).astype(np.float32)
    pol = torch.as_tensor(pol, device=dev)
    val = np.array([g["value"][t, i] for g, t, i in items], np.float32)
    if a is not None and a.value_mix > 0:              # soft value: outcome mixed with the search's value there
        sv = np.array([g["searchv"][t, i] if "searchv" in g else np.nan for g, t, i in items], np.float32)
        ok = np.isfinite(sv)
        val[ok] = (1 - a.value_mix) * val[ok] + a.value_mix * np.clip(sv[ok], 0, 1)
    val = torch.as_tensor(val, device=dev)
    full = T([g["full"][t] for g, t, i in items], np.float32)
    nv = T([g["visits"][t, i] for g, t, i in items], np.float32)          # visits and search values per move
    qv = T([g["q"][t, i] if "q" in g else np.full(3, np.nan, np.float32) for g, t, i in items], np.float32)
    flip = torch.as_tensor(rng.random(len(items)) < 0.5, device=dev)
    xm = x.flip(-1).roll(1, -1)[:, [0, 1, 2, 5, 4, 3, 6]]      # mirror about the head's column; facing right <-> left
    x = torch.where(flip[:, None, None, None], xm, x)
    pol = torch.where(flip[:, None], pol[:, [0, 2, 1]], pol)
    nv = torch.where(flip[:, None], nv[:, [0, 2, 1]], nv)
    qv = torch.where(flip[:, None], qv[:, [0, 2, 1]], qv)
    out = (x, pol, val, full, nv, qv)
    if own:
        out += (own_target(items, dev, idx, rider, flip, n),)
    if fut:
        out += (fut_target(items, dev, idx, flip, n),)
    return out


def own_target(items, dev, idx, rider, flip, n):
    # the ownership target in the rider's frame: 0 mine, 1 another rider's, 2 nobody's; mirrored as the planes
    o = torch.as_tensor(np.stack([g["own"] for g, _, _ in items]).astype(np.int64), device=dev).gather(1, idx)
    cls = torch.where(o < 0, 2, torch.where(o == rider[:, None], 0, 1)).view(len(items), n, n)
    return torch.where(flip[:, None, None], cls.flip(-1).roll(1, -1), cls)


def fut_target(items, dev, idx, flip, n):
    """Per item and horizon k in net.FUT: the frame cell where the rider's head is k turns later (-1: dead, sealed or
    past the game's end by then), in the frame of turn t and mirrored as the planes."""
    tgt = np.full((len(items), len(FUT)), -1, np.int64)
    for b, (g, t, i) in enumerate(items):
        for kk, k in enumerate(FUT):
            t2 = t + k
            if t2 < len(g["bits"]) and g["alive"][t2, i] and not g["sealed"][t2, i]:
                tgt[b, kk] = int(g["heads"][t2, i, 0]) * n + int(g["heads"][t2, i, 1])
    tgt = torch.as_tensor(tgt, device=dev)
    fr = torch.stack([(idx == tgt[:, kk:kk + 1]).float().argmax(1) for kk in range(len(FUT))], 1)
    row, col = fr // n, fr % n
    col = torch.where(flip[:, None], (n - col) % n, col)
    return torch.where(tgt >= 0, row * n + col, torch.full_like(fr, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("net"); ap.add_argument("dirs", nargs="+")
    ap.add_argument("--channels", type=int, default=32); ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--gpool", action="store_true")
    ap.add_argument("--policy-target", choices=["visits", "q", "rpo"], default="visits")
    ap.add_argument("--c-puct", type=float, default=1.25, help="rpo: the search's c_puct (selfplay.C_PUCT)")
    ap.add_argument("--tau", type=float, default=0.01); ap.add_argument("--min-visits", type=int, default=10)
    ap.add_argument("--surprise", action="store_true"); ap.add_argument("--skip-forced", action="store_true")
    ap.add_argument("--resume-reuse", action="store_true")   # a restart counts the resumed steps as rows already trained, so --reuse still waits for new games
    ap.add_argument("--value-mix", type=float, default=0.0, help="weight of the search's root value in the value target")
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--window", type=int, default=20000); ap.add_argument("--reuse", type=float, default=4.0)
    ap.add_argument("--publish", type=int, default=500); ap.add_argument("--min-games", type=int, default=64)
    ap.add_argument("--value-weight", type=float, default=1.0); ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (smoke)")
    ap.add_argument("--own-weight", type=float, default=0.0, help="> 0: the ownership head and its loss weight")
    ap.add_argument("--init", default="", help="warm start from this net when NET does not exist yet (a new run)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); (out / "nets").mkdir(parents=True, exist_ok=True)
    net = AZNet(a.channels, a.blocks, a.gpool, own=a.own_weight > 0).to(dev)
    step, version = 0, 0
    src = a.net if Path(a.net).exists() else a.init             # resume, else warm start (--init: its shape and weights)
    if src:                                                      # (a net without the ownership head: it starts new)
        d = torch.load(src, map_location=dev, weights_only=False)
        if src == a.net:
            step, version = d["step"], d["version"]
        cfg = {k: v for k, v in d.get("cfg", {}).items() if k not in ("own", "fut")}
        if cfg:
            net = make_net(dict(cfg, own=a.own_weight > 0)).to(dev)
        st = {k: w for k, w in d["state"].items() if a.own_weight > 0 or k.split(".")[-2] != "own"}
        missing, unexpected = net.load_state_dict(st, strict=False)
        assert not unexpected and all(k.split(".")[-2] == "own" for k in missing), (missing, unexpected)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    buf, rng = Buffer(a.dirs, a.window), np.random.default_rng(0)
    t0, trained, log, last = time.time(), step * a.batch if a.resume_reuse else 0, open(out / "train.log", "a"), {}
    while time.time() - t0 < a.hours * 3600 and (not a.steps or step < a.steps):
        buf.refresh()
        avail = sum(len(g["rows"]) for g in buf.games)
        total = len(buf.seen)
        if len(buf.games) < a.min_games or (not a.steps and trained > a.reuse * buf.total_rows):
            time.sleep(5); continue
        net.train()
        b = to_batch(buf.sample(a.batch, rng), dev, rng, a, own=a.own_weight > 0)
        x, pol, val, full, nv, qv = b[:6]
        if a.own_weight > 0:
            logits, v, ol = net(x, with_own=True)
            lo = torch.nn.functional.cross_entropy(ol, b[6])
        else:
            logits, v = net(x); lo = torch.zeros((), device=dev)
        if a.policy_target == "rpo":
            pol = rpo_target(torch.softmax(logits.detach().float(), 1), qv, nv, pol, a.c_puct)
        # policy rows: full searches only, and not forced moves (a single move searched: nothing to learn)
        w = full * ((nv > 0).sum(1) >= 2).float() if a.skip_forced else full
        ce = -(pol * torch.log_softmax(logits, 1)).sum(1)
        if a.surprise:                    # KataGo's policy surprise: 1/2 + 1/2 KL(target || prior) / batch mean
            with torch.no_grad():
                prior = torch.softmax(logits.float(), 1).clamp(min=1e-9)
                kl = (pol * (torch.log(pol.clamp(min=1e-9)) - torch.log(prior))).sum(1).clamp(min=0)
                m = (kl * w).sum() / w.sum().clamp(min=1)
            lp = (ce * w * (0.5 + 0.5 * kl / m.clamp(min=1e-9))).sum() / w.sum().clamp(min=1)
        else:
            lp = (ce * w).sum() / w.sum().clamp(min=1)
        lv = ((v - val) ** 2).mean()
        loss = lp + a.value_weight * lv + a.own_weight * lo
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; trained += a.batch
        last = {k: last.get(k, x_.item()) * .99 + x_.item() * .01 for k, x_ in (("lp", lp), ("lv", lv), ("lo", lo))}
        if step % a.publish == 0:
            version += 1
            d = {"cfg": net.cfg, "state": net.state_dict(), "step": step, "version": version}
            tmp = str(a.net) + ".tmp"; torch.save(d, tmp); os.replace(tmp, a.net)
            torch.save(d, out / "nets" / f"v{version:04d}.pt")
            r = {"version": version, "step": step, "games": total, "window_games": len(buf.games), "rows": avail,
                 "policy_ce": round(last["lp"], 4), "value_mse": round(last["lv"], 4), "own_ce": round(last["lo"], 4), "seconds": round(time.time() - t0)}
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()


if __name__ == "__main__":
    main()
