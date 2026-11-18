"""AlphaZero self-play for the pilot: G games at once, one search tree per game serving EVERY rider (decoupled PUCT:
at each node each active rider picks its own move from its own statistics; the joint move makes the child), the
leaves of all trees evaluated in one batch on the GPU. Leaf = the net's value (no territory anywhere); sealed riders
and the end of the game are scored by game.py. Exploration: Dirichlet noise at every root, moves sampled from the
visits for the first --temp-turns turns. Every game is stored whole (moves, every turn's state, visits, root values).

    python selfplay.py OUT --size 32 --riders 4 --sims 64 --parallel 128 --games 256 [--net WEIGHTS.pt] [--seed 0]
"""
import argparse, os, time
from pathlib import Path

import numpy as np
import torch
from numba import njit

import game as G
from game import DC, DR, TURN, nb_usable
from net import AZNet, frames, make_net

C_PUCT, DIR_ALPHA, DIR_EPS = 1.25, 0.5, 0.25
SEARCH = (C_PUCT, 0.0)                             # (c_puct, first-play urgency reduction) unless a root says otherwise
HALF = False


@njit(cache=True)
def legal_moves(board, heads, heading, act):
    R = act.shape[0]
    n = board.shape[0]
    out = np.zeros((R, 3), np.bool_)
    for i in range(R):
        if not act[i]:
            continue
        for m in range(3):
            d = (heading[i] + TURN[m]) % 4
            out[i, m] = board[(heads[i, 0] + DR[d]) % n, (heads[i, 1] + DC[d]) % n] == 0
    return out


@njit(cache=True)
def leaf_values(board, heads, alive, sealed, death, fixed, turn, s_net):
    """Every rider's place among all R (game.places' scale): known death turns compared directly, an active rider
    from the net (its place among the living, shifted past the dead), a sealed rider against an active one: 1 if the
    active one's own bound ends before, else 1/2."""
    R = alive.shape[0]
    dead = 0
    nal = 0
    for i in range(R):
        if alive[i]:
            nal += 1
        else:
            dead += 1
    bound = np.full(R, -1, np.int64)
    out = np.zeros(R)
    for i in range(R):
        if alive[i] and not sealed[i]:
            out[i] = (dead + s_net[i] * max(0, nal - 1)) / (R - 1)
            continue
        ti = fixed[i] if alive[i] else death[i]
        s = 0.0
        for j in range(R):
            if j == i:
                continue
            if not alive[j]:
                tj = death[j]
            elif sealed[j]:
                tj = fixed[j]
            else:
                if not alive[i]:
                    continue                     # I am dead, they are not: they outlive me
                if bound[j] < 0:
                    bound[j] = turn + nb_usable(board, heads[j, 0], heads[j, 1]) + 1
                s += 1.0 if bound[j] < ti else 0.5
                continue
            if tj < ti:
                s += 1.0
            elif tj == ti:
                s += 0.5
        out[i] = s / (R - 1)
    return out


class Node:
    __slots__ = ("board", "heads", "heading", "alive", "death", "sealed", "fixed", "turn", "act", "legal",
                 "P", "Praw", "N", "W", "V", "kids", "terminal", "cfg")

    def __init__(self, st, cfg=None):
        self.cfg = cfg or SEARCH                   # (c_puct, fpu reduction): inherited by every child
        for k in ("board", "heads", "heading", "alive", "death", "sealed", "fixed", "turn"):
            setattr(self, k, st[k])
        self.act = self.alive & ~self.sealed
        self.legal = legal_moves(self.board, self.heads, self.heading, self.act)
        R = len(self.alive)
        self.P = self.Praw = None
        self.N = np.zeros((R, 3)); self.W = np.zeros((R, 3)); self.V = None
        self.kids = {}
        self.terminal = not self.act.any()
        if self.terminal:
            self.V = G.places(G.final_death(self.alive, self.sealed, self.death, self.fixed), np.ones(R, np.bool_))

    def child(self, a):
        st = dict(board=self.board.copy(), heads=self.heads.copy(), heading=self.heading.copy(),
                  alive=self.alive.copy(), death=self.death.copy(), sealed=self.sealed.copy(), fixed=self.fixed.copy())
        st["turn"] = G.step_active(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["death"],
                                   self.turn, a)
        G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], st["turn"], False)
        return Node(st, self.cfg)

    def select(self):
        c, fpu = self.cfg
        Q = np.where(self.N > 0, self.W / np.maximum(self.N, 1), self.V[:, None] - fpu)
        U = c * self.P * np.sqrt(self.N.sum(1) + 1)[:, None] / (1 + self.N)
        sc = np.where(self.legal, Q + U, -np.inf)
        a = sc.argmax(1).astype(np.int32)
        a[~self.act] = 0
        return a


def descend(root):
    node, path = root, []
    while True:
        if node.terminal or node.P is None:
            return path, node
        a = node.select()
        path.append((node, a))
        key = a.tobytes()
        kid = node.kids.get(key)
        if kid is None:
            kid = node.kids[key] = node.child(a)
        node = kid


def backup(path, v):
    for node, a in path:
        m = node.act
        idx = np.flatnonzero(m)
        node.N[idx, a[idx]] += 1
        node.W[idx, a[idx]] += v[idx]


def noisy(P, legal, act, rng):
    out = P.copy()
    for i in np.flatnonzero(act):
        k = np.flatnonzero(legal[i])
        if len(k) > 1:
            out[i, k] = (1 - DIR_EPS) * P[i, k] + DIR_EPS * rng.dirichlet([DIR_ALPHA] * len(k))
    return out


@torch.no_grad()
def evaluate(net, nodes, dev):
    """Set P (masked softmax) and V on each node (all non-terminal, unevaluated)."""
    boards = torch.as_tensor(np.stack([x.board for x in nodes]), device=dev)
    heads = torch.as_tensor(np.stack([x.heads for x in nodes]), device=dev)
    heading = torch.as_tensor(np.stack([x.heading for x in nodes]).astype(np.int64), device=dev)
    alive = torch.as_tensor(np.stack([x.alive for x in nodes]), device=dev)
    leaf, rider = [], []
    for k, x in enumerate(nodes):
        for i in np.flatnonzero(x.act):
            leaf.append(k); rider.append(i)
    lt, rt = torch.as_tensor(leaf, device=dev), torch.as_tensor(rider, device=dev)
    x, _ = frames(boards, heads, heading, alive, lt, rt)
    with torch.autocast(dev.type, dtype=torch.float16, enabled=HALF):
        logits, v = net(x)
    logits, v = logits.float().cpu().numpy(), v.float().cpu().numpy()
    R = nodes[0].alive.shape[0]
    s = {k: np.full(R, np.nan) for k in range(len(nodes))}
    P = {k: np.zeros((R, 3)) for k in range(len(nodes))}
    for f, (k, i) in enumerate(zip(leaf, rider)):
        s[k][i] = v[f]
        lg = np.where(nodes[k].legal[i], logits[f], -np.inf)
        if np.isinf(lg).all():
            P[k][i] = 1 / 3
        else:
            e = np.exp(lg - lg.max()); P[k][i] = e / e.sum()
    for k, x in enumerate(nodes):
        x.P = x.Praw = P[k]
        x.V = leaf_values(x.board, x.heads, x.alive, x.sealed, x.death, x.fixed, x.turn, s[k])


def load_net(path, dev, cfg=None):
    if path and Path(path).exists():
        d = torch.load(path, map_location=dev)
        net = make_net(d["cfg"]); net.load_state_dict(d["state"])
    else:
        net = make_net(cfg or {})
    return net.to(dev).eval()


def play(a):
    global HALF, DIR_ALPHA, DIR_EPS, SEARCH
    DIR_ALPHA, DIR_EPS = a.dir_alpha, a.dir_eps
    SEARCH = (a.cpuct, a.fpu)
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    HALF = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7     # Pascal is slow at fp16
    torch.backends.cudnn.benchmark = True
    cfg = dict(c=a.channels, blocks=a.blocks, gpool=a.gpool)
    net = load_net(a.net, dev, cfg)
    net_mtime = os.path.getmtime(a.net) if a.net and Path(a.net).exists() else 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    next_seed, done, t0, sims_total = a.seed, 0, time.time(), 0

    def start():
        nonlocal next_seed
        sd = next_seed; next_seed += 1
        st = G.new_game(a.size, a.riders, np.random.default_rng(sd))
        rec = dict(seed=sd, start=np.concatenate([st["heads"], st["heading"][:, None]], 1).copy(),
                   bits=[], heads=[], heading=[], alive=[], sealed=[], visits=[], rootv=[], moves=[], turn=[], full=[],
                   q=[], rootq=[])
        return dict(st=st, root=Node(st), rec=rec, t=time.time(), sims=0, full=True)

    live = [start() for _ in range(min(a.parallel, a.games))]
    started = len(live)
    while live:
        if a.net and Path(a.net).exists() and os.path.getmtime(a.net) != net_mtime:
            net_mtime = os.path.getmtime(a.net); net = load_net(a.net, dev, cfg)
        for g in live:                                   # playout cap randomization (KataGo): a full search on a
            g["full"] = a.full_frac <= 0 or rng.random() < a.full_frac   # share of turns, recorded as policy targets
            g["budget"] = (a.full_sims if a.full_frac > 0 else a.sims) if g["full"] else a.sims
        for sim in range(max(g["budget"] for g in live) + 1):
            need, paths = [], []
            for g in live:
                if sim > g["budget"]:
                    continue
                path, leaf = descend(g["root"])
                if leaf.terminal:
                    backup(path, leaf.V)
                else:
                    need.append(leaf); paths.append(path)
            if need:
                evaluate(net, need, dev)
                for leaf, path in zip(need, paths):
                    backup(path, leaf.V)
            for g in live:
                r = g["root"]
                if sim == 0 and r.P is not None and not r.terminal:
                    r.P = noisy(r.Praw, r.legal, r.act, rng) if g["full"] else r.Praw
            sims_total += sum(1 for g in live if sim <= g["budget"])
        nxt = []
        for g in live:
            st, root, rec = g["st"], g["root"], g["rec"]
            R = len(st["alive"])
            moves = np.zeros(R, np.int32)
            for i in np.flatnonzero(root.act):
                n = root.N[i] * root.legal[i]
                if n.sum() == 0:
                    moves[i] = int(np.argmax(root.legal[i])) if root.legal[i].any() else 0
                elif st["turn"] < a.temp_turns:
                    moves[i] = rng.choice(3, p=n / n.sum())
                else:
                    moves[i] = int(np.argmax(n))
            rec["bits"].append(np.packbits(st["board"].ravel())); rec["heads"].append(st["heads"].copy())
            rec["heading"].append(st["heading"].copy()); rec["alive"].append(st["alive"].copy())
            rec["sealed"].append(st["sealed"].copy()); rec["turn"].append(st["turn"])
            rec["visits"].append((root.N * root.act[:, None]).astype(np.float32)); rec["rootv"].append(root.V.astype(np.float32))
            with np.errstate(invalid="ignore", divide="ignore"):    # each move's search value and the root's (all-R scale)
                rec["q"].append(np.where(root.N > 0, root.W / root.N, np.nan).astype(np.float32))
                rec["rootq"].append((root.W.sum(1) / root.N.sum(1)).astype(np.float32))
            rec["moves"].append(moves.copy()); rec["full"].append(g["full"])
            st["turn"] = G.step_active(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["death"],
                                       st["turn"], moves)
            before = st["sealed"].copy()
            G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], st["turn"], True)
            if G.active_count(st["alive"], st["sealed"]) == 0 or st["turn"] >= a.size * a.size:
                dt = G.final_death(st["alive"], st["sealed"], st["death"], st["fixed"])
                arr = {k: np.array(v) for k, v in rec.items() if k not in ("seed", "start")}
                tmp = out / f".{rec['seed']}.part"
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **arr, seed=rec["seed"], start=rec["start"], death=dt,
                                        places=G.places(dt, np.ones(R, np.bool_)), size=a.size, sims=a.sims,
                                        net=str(a.net or ""), net_mtime=net_mtime, seconds=time.time() - g["t"])
                os.replace(tmp, out / f"{rec['seed']}.npz")
                done += 1
                if done % a.report == 0:
                    el = time.time() - t0
                    print(f"{done} games, {sims_total / el:.0f} sims/s, {done / el * 3600:.0f} games/h", flush=True)
                if started < a.games:
                    nxt.append(start()); started += 1
                continue
            kid = root.kids.get(moves.tobytes())
            if kid is not None and (st["sealed"] == before).all() and kid.P is not None:
                kid.fixed = st["fixed"].copy()
                g["root"] = kid
            else:
                g["root"] = Node(dict(st, board=st["board"].copy(), heads=st["heads"].copy(),
                                      heading=st["heading"].copy(), alive=st["alive"].copy(),
                                      death=st["death"].copy(), sealed=st["sealed"].copy(), fixed=st["fixed"].copy()))
            nxt.append(g)
        live = nxt
    el = time.time() - t0
    print(f"DONE {done} games in {el:.0f} s: {sims_total / el:.0f} sims/s, {done / el * 3600:.0f} games/h", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=32); ap.add_argument("--riders", type=int, default=4)
    ap.add_argument("--sims", type=int, default=64); ap.add_argument("--parallel", type=int, default=128)
    ap.add_argument("--games", type=int, default=256); ap.add_argument("--net", default="")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--temp-turns", type=int, default=15)
    ap.add_argument("--report", type=int, default=16); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--channels", type=int, default=48); ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--gpool", action="store_true")
    ap.add_argument("--full-frac", type=float, default=0.0, help="share of turns searched with --full-sims (0: all at --sims)")
    ap.add_argument("--full-sims", type=int, default=256)
    ap.add_argument("--cpuct", type=float, default=C_PUCT); ap.add_argument("--fpu", type=float, default=0.0)
    ap.add_argument("--dir-alpha", type=float, default=DIR_ALPHA); ap.add_argument("--dir-eps", type=float, default=DIR_EPS)
    play(ap.parse_args())


if __name__ == "__main__":
    main()
