"""Train and score a foveated move net (13 Nov): the window net (net1's shape: 256-128, the 15x15 window and the alive
count) with extra inputs: the coarse bands and/or the nearest heads (fovea.py), on the first GAMES games of the learning
curves' pool. A checkpoint every half pass is scored on the reference set's half A (the share of positions whose first
choice is the strong search's move, hard and random averaged); the best is reported on half B, also with its extra
inputs zeroed (do they change its moves?).

    python fovea_train.py OUT.json --parts coarse heads [--games 100 --passes 30 --lr 1e-3]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fovea as F  # noqa: E402
import score_select as SS  # noqa: E402
from agents.mcts.train import train as T  # noqa: E402

CROP = 15
GL = False          # set in main: the glimpse inputs are loaded


def load_games(paths, fdir, keep, dev, labels_dir=None):
    """Inputs on `dev`, one game at a time: bytes (window 0/1, alive count, coarse fullness x 255) and heads (16-bit);
    batch() turns rows into the net's floats."""
    W = 3 * CROP * CROP
    sizes = [len(np.load(p)["value"]) for p in paths]
    XB = torch.empty((sum(sizes), W + 1 + F.COARSE), dtype=torch.uint8, device=dev)   # filled in place: no second copy
    XH = torch.empty((sum(sizes), F.HEADS), dtype=torch.float16, device=dev)
    XG = torch.zeros((sum(sizes), F.GLIMPSE if GL else 0), dtype=torch.uint8, device=dev)
    at = 0
    vis, val, mask = [], [], []
    for p in paths:
        d = np.load(p)
        f = np.load(Path(fdir) / Path(p).name)
        if labels_dir:                              # the same game relabelled (relabel.py): its visits and q
            lb = np.load(Path(labels_dir) / Path(p).name)
            d = {**{k: d[k] for k in d.files}, "visits": lb["visits"], "q": lb["q"]}
        w = T._crop(d["window"], CROP).reshape(len(d["value"]), -1).astype(np.uint8)
        b = np.concatenate([w, d["alive_count"][:, None].astype(np.uint8),
                            np.rint(f["coarse"].astype(np.float32) * 255).astype(np.uint8)], 1)
        XB[at:at + len(b)] = torch.as_tensor(b, device=dev)
        XH[at:at + len(b)] = torch.as_tensor(f["heads"], dtype=torch.float16, device=dev)
        if GL:
            XG[at:at + len(b)] = torch.as_tensor(f["glimpse"], device=dev)
        at += len(b)
        vis.append(np.concatenate([d["visits"], d["q"]], 1)); val.append(d["value"])
        mask.append(((d["kind"] == 2) & (d["iterations"] >= 800)).astype(np.float32))
    return (XB, XH, XG), np.concatenate(vis), np.concatenate(val).astype(np.float32), np.concatenate(mask)


def search_value(visits, q):
    """The teacher search's value of each position (22 Nov, Tiago: a learned leaf that beats territory): its root
    moves' values weighted by their visits, which is what the root's mean backed-up value is; the game's outcome
    when the search left nothing (no visits)."""
    n = visits.sum(1)
    return np.where(n > 0, (visits * q).sum(1) / np.maximum(n, 1), np.nan)


def batch(X, idx, parts):
    """The net's float inputs for rows idx: window, alive count / 17[, coarse][, heads]."""
    xb, xh, xg = X
    W = 3 * CROP * CROP
    b = xb[idx].float()
    cols = [b[:, :W], b[:, W:W + 1] / 17.0]
    if "coarse" in parts:
        cols.append(b[:, W + 1:] / 255.0)
    if "heads" in parts:
        cols.append(xh[idx].float())
    if "glimpse" in parts:
        cols.append(xg[idx].float())
    return torch.cat(cols, 1)


def ref_inputs(p, parts):
    w = T._crop(p["window"], CROP).reshape(len(p["turn"]), -1).astype(np.float32)
    cols = [w, (p["alive_count"] / 17.0)[:, None].astype(np.float32)]
    co, he, gl = [], [], []
    for k in range(len(p["turn"])):
        r = F.features(p["board"][k], p["heads"][k], p["heading"][k], p["alive"][k], int(p["rider"][k]), "glimpse" in parts)
        co.append(np.rint(r[0] * 255) / 255); he.append(r[1].astype(np.float16).astype(np.float32))
        if "glimpse" in parts:
            gl.append(r[2].astype(np.float32))
    if "coarse" in parts:
        cols.append(np.array(co, np.float32))
    if "heads" in parts:
        cols.append(np.array(he, np.float32))
    if "glimpse" in parts:
        cols.append(np.array(gl, np.float32))
    return np.concatenate(cols, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--parts", nargs="*", default=[], choices=("coarse", "heads", "glimpse"))
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--labels-dir", help="relabelled copies of the games (relabel.py): their visits and q are the labels")
    ap.add_argument("--value-target", choices=("outcome", "search"), default="outcome",
                    help="the value head's target: the rider's final place (as before) or the search's root value")
    ap.add_argument("--target", choices=("visits", "value", "best"), default="visits", help="best: each move's probability of being the best given its value's uncertainty (sd = --c / sqrt(visits)), by sampling; value: the moves weighted by "
                    "their search value, softmax((q - max q) / tau) over moves with >= 10 visits (Tiago 13 Nov: a move "
                    "is not wrong unless shown worse; equivalent paths stay near equal)")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="initial weights and sample order")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", default=str(HERE.parent / "curve" / "split"))
    ap.add_argument("--fdir", default=str(HERE / "data"), help="the inputs' folder; FOVEA_LAYOUT names their layout")
    ap.add_argument("--refset", default=str(HERE.parent / "refset"))
    a = ap.parse_args()
    global GL
    GL = "glimpse" in a.parts
    paths = Path(a.split, "pool.txt").read_text().split()[:a.games]
    W = 3 * CROP * CROP + 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, visits, value, pmask = load_games(paths, a.fdir, None, dev, a.labels_dir)
    halves = {h: SS.load_positions(a.refset, h) for h in ("A", "B")}
    rx = {h: ref_inputs(p, a.parts) for h, p in halves.items()}
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    layers, width = [], rx["A"].shape[1]
    for h in a.hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    net = nn.Sequential(*layers).to(dev)
    pol, vhead = nn.Linear(width, 3).to(dev), nn.Linear(width, 1).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(pol.parameters()) + list(vhead.parameters()), lr=a.lr)
    visits, qv = visits[:, :3], visits[:, 3:]
    if a.target == "value":
        ok = visits >= 10
        z = np.where(ok, qv, -np.inf)
        z = z - np.where(ok.any(1, keepdims=True), z.max(1, keepdims=True), 0)
        w = np.where(ok, np.exp(z / a.tau), 0.0)
        single = ok.sum(1) < 2                     # fewer than two trusted moves: the visits as before
        t = np.where(single[:, None], visits / np.maximum(1, visits.sum(1, keepdims=True)), w / np.maximum(1e-12, w.sum(1, keepdims=True)))
        print(f"value targets: {(~single).mean():.3f} of samples with two or more trusted moves; mean top weight "
              f"{t.max(1)[~single].mean():.3f} (visits: {(visits.max(1) / np.maximum(1, visits.sum(1)))[~single].mean():.3f})", flush=True)
    elif a.target == "best":                     # P(move is best): values with sd c / sqrt(visits), 64 draws
        ok = visits >= 10
        sd = a.c / np.sqrt(np.maximum(visits, 1))
        g = np.random.default_rng(7)
        t = np.zeros(visits.shape)
        for s0 in range(0, len(visits), 200_000):
            sl = slice(s0, s0 + 200_000)
            draw = qv[sl, None, :] + sd[sl, None, :] * g.standard_normal((len(qv[sl]), 64, 3))
            draw = np.where(ok[sl, None, :], draw, -np.inf)
            t[sl] = np.stack([(draw.argmax(2) == m).mean(1) for m in range(3)], 1)
        single = ok.sum(1) < 2
        t = np.where(single[:, None], visits / np.maximum(1, visits.sum(1, keepdims=True)), t)
        print(f"best targets: mean top weight {t.max(1)[~single].mean():.3f}", flush=True)
    else:
        t = visits / np.maximum(1, visits.sum(1, keepdims=True))
    if a.value_target == "search":
        sv = search_value(visits, qv)
        value = np.where(np.isnan(sv), value, sv).astype(np.float32)
        print(f"value head on the search's root value: mean {value.mean():.3f}, sd {value.std():.3f}", flush=True)
    tp = torch.as_tensor(t, device=dev, dtype=torch.float32)
    V, M = torch.as_tensor(value, device=dev), torch.as_tensor(pmask, device=dev)

    @torch.no_grad()
    def score(h, zero_extra=False):
        xi = rx[h].copy()
        if zero_extra:
            xi[:, W:] = 0
        lg = pol(net(torch.as_tensor(xi, device=dev))).cpu().numpy()
        p = halves[h]
        hit = np.where(p["legal"], lg, -1e9).argmax(1) == p["reference"]
        return {s: float(hit[p["set"] == s].mean()) for s in ("hard", "random")}, hit, lg

    best, hist, t0 = None, [], time.time()
    half = len(value) // 2
    for ep in range(a.passes):
        order = rng.permutation(len(value))
        for part in (order[:half], order[half:]):
            for s0 in range(0, len(part), 1024):
                idx = torch.as_tensor(part[s0:s0 + 1024], device=dev)
                z = net(batch(X, idx, a.parts))
                loss = -((tp[idx] * torch.log_softmax(pol(z), 1)).sum(1) * M[idx]).sum() / M[idx].sum().clamp(min=1) \
                    + ((torch.sigmoid(vhead(z)).squeeze(-1) - V[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            r, _, _ = score("A")
            m = (r["hard"] + r["random"]) / 2
            hist.append(r)
            if best is None or m > best[0]:
                best = (m, {k: v.detach().clone() for k, v in
                            {**{"n." + k: v for k, v in net.state_dict().items()},
                             **{"p." + k: v for k, v in pol.state_dict().items()},
                             **{"v." + k: v for k, v in vhead.state_dict().items()}}.items()})
    net.load_state_dict({k[2:]: v for k, v in best[1].items() if k.startswith("n.")})
    pol.load_state_dict({k[2:]: v for k, v in best[1].items() if k.startswith("p.")})
    vhead.load_state_dict({k[2:]: v for k, v in best[1].items() if k.startswith("v.")})
    torch.save({"net": net.state_dict(), "pol": pol.state_dict(), "vh": vhead.state_dict(), "parts": a.parts, "hidden": a.hidden,
                "value_target": a.value_target}, a.out[:-5] + ".pt")
    rB, hitB, lgB = score("B")
    res = {"parts": a.parts, "games": a.games, "samples": int(len(value)), "best_A": best[0], "B": rB, "history_A": hist,
           "seconds": time.time() - t0}
    if a.parts:
        rZ, _, lgZ = score("B", zero_extra=True)
        p = halves["B"]
        same = float((np.where(p["legal"], lgB, -1e9).argmax(1) == np.where(p["legal"], lgZ, -1e9).argmax(1)).mean())
        res["B_extra_zeroed"], res["B_same_move_when_zeroed"] = rZ, same
    # how well the net fits its OWN labels (the 800-iteration search's most visited move), on hard positions (net1's own
    # first choice differs from the label) and easy ones, on the training games and on the 20 validation games
    from agents.mcts.standard import load_net
    sys.path.insert(0, str(HERE.parent))
    from refset import first_choice
    net1 = load_net(str(HERE.parent / "loop_table/code/agents/mcts/weights/net1.npz"))

    @torch.no_grad()
    def fit(Xs, vis, pm, rows):
        rows = rows[pm[rows] > 0]
        W0 = 3 * CROP * CROP
        b = np.concatenate([Xs[0][torch.as_tensor(rows[k:k + 8192], device=dev), :W0 + 1].cpu().numpy()
                            for k in range(0, len(rows), 8192)]).astype(np.float32)    # the window and alive count only
        win15 = b[:, :W0].reshape(-1, 3, CROP, CROP)
        n1 = first_choice(net1, win15, b[:, W0])
        legal = np.stack([win15[:, 0, CROP // 2 - 1, CROP // 2] == 0, win15[:, 0, CROP // 2, CROP // 2 - 1] == 0,
                          win15[:, 0, CROP // 2, CROP // 2 + 1] == 0], 1)
        lab = vis[rows][:, :3].argmax(1)
        lg = np.concatenate([pol(net(batch(Xs, torch.as_tensor(rows[k:k + 8192], device=dev), a.parts))).cpu().numpy()
                             for k in range(0, len(rows), 8192)])
        hit = np.where(legal, lg, -1e9).argmax(1) == lab
        hard = np.where(legal, n1, -1e9).argmax(1) != lab
        return {"hard": float(hit[hard].mean()), "easy": float(hit[~hard].mean()), "hard_share": float(hard.mean())}
    sub = np.random.default_rng(1).choice(len(value), min(200_000, len(value)), replace=False)
    res["fit_train"] = fit(X, visits, pmask, sub)
    vX, vvis, _, vpm = load_games(Path(a.split, "val.txt").read_text().split(), a.fdir, None, dev)
    res["fit_val"] = fit(vX, vvis, vpm, np.arange(len(vvis)))
    np.save(a.out[:-5] + "_hitB.npy", hitB)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "history_A"}), flush=True)


if __name__ == "__main__":
    main()
