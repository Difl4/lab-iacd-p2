"""Ring growth to the full board (13 Nov, Tiago's plan): an MLP (256-128) whose input is the board in the rider's frame,
EXACT inside the current region and 2x2 block averages outside it, plus the 8 nearest heads (exact) and the alive count.
The exact region is a set of 2x2 blocks (a block's distance = its farthest cell's Chebyshev distance from the head),
so its edge always lines up with the blocks. Arms (all on value targets, the same labelled positions, the same total
samples):
  grow_full   the region grows from radius 2 to the whole board, one radius step at a time; at step k only positions
              whose locality_v2 label is <= k train (the curriculum);
  grow_all    the same growth, every position at every step;
  direct      the whole board exact from the start (no growth);
  fixed7      exact up to radius 7, 2x2 beyond, fixed (the design of the best ladder rung).
When blocks turn exact each of their 4 cells inherits a quarter of the block's first-layer weights: the net computes
the same function at the switch. Checkpoints scored on reference-set half A (growth arms: only once the whole board is
exact); the best reported on half B (match) and on reference set v2 (pass at z = 2, regret).

    python grow_train.py ARM OUT.json [--per-stage 50000 --final 1600000 --tau 0.01]
"""
import argparse, glob, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fovea as F  # noqa: E402
import score_v2 as V  # noqa: E402

N, NB = 128, 64
RADII = tuple(range(2, 65, 2))
cell_r, cell_c = np.divmod(np.arange(N * N), N)
CELL_D = np.maximum(np.abs(cell_r - N // 2), np.abs(cell_c - N // 2))
BLOCK_OF = (cell_r // 2) * NB + cell_c // 2
BLOCK_D = np.zeros(NB * NB, np.int64)
np.maximum.at(BLOCK_D, BLOCK_OF, CELL_D)


def value_target(vis, q, tau):
    vis, q = vis.astype(np.float64), q.astype(np.float64)
    ok = vis >= 10
    z = np.where(ok, q, -np.inf)
    z = z - np.where(ok.any(1, keepdims=True), z.max(1, keepdims=True), 0)
    w = np.where(ok, np.exp(z / tau), 0.0)
    single = ok.sum(1) < 2
    return np.where(single[:, None], vis / np.maximum(1, vis.sum(1, keepdims=True)), w / np.maximum(1e-12, w.sum(1, keepdims=True)))


def load(games, loc_dir, tau, dev):
    bits, heads, alive, tgt, val, pm, label = [], [], [], [], [], [], []
    for g in games:
        d = np.load(HERE / "grow" / Path(g).name)
        lf = Path(loc_dir) / Path(g).name if loc_dir else None
        if lf is not None and lf.exists():
            L = np.load(lf, allow_pickle=True)
            rows = L["index"]                              # the labelled positions (choice, full search >= 800)
            lab = L["locality"]
        else:                                              # no labels: every full search with two moves or more
            rows = np.flatnonzero((d["kind"] == 2) & (d["iterations"] >= 800) & ((d["visits"] > 0).sum(1) >= 2))
            lab = np.zeros(len(rows), np.int64)
        bits.append(d["bits"][rows]); heads.append(d["heads"][rows]); alive.append(d["alive_count"][rows] / 17.0)
        tgt.append(value_target(d["visits"][rows], d["q"][rows], tau)); val.append(d["value"][rows])
        label.append(np.minimum(lab, len(RADII) - 1))
    cat = lambda xs, t: torch.as_tensor(np.concatenate(xs), dtype=t, device=dev)   # noqa: E731
    return (cat(bits, torch.uint8), cat(heads, torch.float16), cat(alive, torch.float32), cat(tgt, torch.float32),
            cat(val, torch.float32), np.concatenate(label))


SHIFTS = None


def inputs(bits, heads, alive, exact_cells, coarse_blocks):
    global SHIFTS
    if SHIFTS is None or SHIFTS.device != bits.device:
        SHIFTS = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    img = ((bits[:, :, None] >> SHIFTS) & 1).reshape(len(bits), N * N).float()
    blocks = nn.functional.avg_pool2d(img.view(-1, 1, N, N), 2).view(len(bits), NB * NB)
    return torch.cat([img * exact_cells, blocks * coarse_blocks, heads.float(), alive[:, None]], 1)


def masks(radius, dev):
    exact_b = BLOCK_D <= radius
    return (torch.as_tensor(exact_b[BLOCK_OF], dtype=torch.float32, device=dev),
            torch.as_tensor(~exact_b, dtype=torch.float32, device=dev), exact_b)


def ref_inputs(p):
    bits, heads = [], []
    for k in range(len(p["turn"])):
        i = int(p["rider"][k])
        place, _, _ = F.frame_of(int(p["heads"][k][i, 0]), int(p["heads"][k][i, 1]), int(p["heading"][k][i]))
        fr = np.zeros(N * N, np.uint8)
        fr[place] = p["board"][k].ravel() != 0
        bits.append(np.packbits(fr))
        heads.append(F.features(p["board"][k], p["heads"][k], p["heading"][k], p["alive"][k], i)[1])
    return np.array(bits), np.array(heads, np.float16), (p["alive_count"] / 17.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("grow_full", "grow_all", "direct", "fixed7"))
    ap.add_argument("out")
    ap.add_argument("--per-stage", type=int, default=50_000)
    ap.add_argument("--final", type=int, default=1_600_000)
    ap.add_argument("--check", type=int, default=200_000)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--locality", default=str(HERE.parent / "locality20_v2"), help="'' for none (all positions)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    games = (HERE.parent / "curve" / "split" / "pool.txt").read_text().split()[:a.games]
    B, H, A, T, VAL, LAB = load(games, a.locality, a.tau, dev)
    n = len(LAB)
    halves = {h: V.positions(h) for h in ("A", "B")}
    refin = {h: [torch.as_tensor(x, device=dev) for x in ref_inputs(p)] for h, p in halves.items()}
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    width = N * N + NB * NB + F.HEADS + 1
    first = nn.Linear(width, 256)
    body = nn.Sequential(first, nn.ReLU(), nn.Linear(256, 128), nn.ReLU()).to(dev)
    pol, vh = nn.Linear(128, 3).to(dev), nn.Linear(128, 1).to(dev)
    opt = torch.optim.Adam(list(body.parameters()) + list(pol.parameters()) + list(vh.parameters()), lr=a.lr)
    growth = a.arm.startswith("grow")
    radii = list(RADII) if growth else [64 if a.arm == "direct" else 7]
    k = 0
    ex_c, co_b, exact_b = masks(radii[0], dev)

    def inherit(old_exact_b, new_exact_b):
        """Blocks turning exact: each of their cells takes a quarter of the block's weights (same function)."""
        turned = np.flatnonzero(new_exact_b & ~old_exact_b)
        if len(turned) == 0:
            return
        with torch.no_grad():
            W = first.weight
            for b in turned:
                cells = np.flatnonzero(BLOCK_OF == b)
                W[:, torch.as_tensor(cells, device=dev)] = (W[:, N * N + b] / 4.0)[:, None]

    @torch.no_grad()
    def score(h, pick=False):
        body.eval()
        x = inputs(refin[h][0], refin[h][1], refin[h][2], ex_c, co_b)
        lg = pol(body(x)).cpu().numpy()
        body.train()
        p = halves[h]
        mv = np.where(p["legal"], lg, -1e9).argmax(1)
        ok, reg = V.judge(p, mv, 2)
        r = {s: float(ok[p["set"] == s].mean()) for s in ("hard", "random")}
        return (r, mv) if pick else r

    def train(samples, pool):
        done = 0
        while done < samples:
            idx = rng.permutation(pool)[: samples - done]
            for s0 in range(0, len(idx), 512):
                rows = torch.as_tensor(idx[s0:s0 + 512], device=dev)
                z = body(inputs(B[rows], H[rows], A[rows], ex_c, co_b))
                loss = -(T[rows] * torch.log_softmax(pol(z), 1)).sum(1).mean() + ((torch.sigmoid(vh(z)).squeeze(-1) - VAL[rows]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            done += len(idx)

    best, hist, t0 = None, [], time.time()
    allrows = np.arange(n)
    if growth:
        for k, r in enumerate(radii):
            if k > 0:
                old = exact_b
                ex_c, co_b, exact_b = masks(r, dev)
                inherit(old, exact_b)
            pool = allrows if a.arm == "grow_all" else allrows[LAB <= k]
            if len(pool):
                train(a.per_stage, pool)
            if k % 4 == 3 or k == len(radii) - 1:
                s = score("A"); hist.append((k, r, s))
                print(f"radius {r}: {len(pool)} positions eligible; half A pass hard {s['hard']:.3f} random {s['random']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    phase = a.final if growth else a.final + a.per_stage * len(RADII)
    for c in range(0, phase, a.check):
        train(min(a.check, phase - c), allrows)
        s = score("A"); hist.append(("full", c + a.check, s))
        m = (s["hard"] + s["random"]) / 2
        print(f"{a.arm} {c + a.check} samples on the final input: half A pass hard {s['hard']:.3f} random {s['random']:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if best is None or m > best[0]:
            best = (m, {k_: v.detach().clone() for k_, v in {**{"b." + x: y for x, y in body.state_dict().items()},
                                                            **{"p." + x: y for x, y in pol.state_dict().items()}}.items()})
    body.load_state_dict({x[2:]: y for x, y in best[1].items() if x.startswith("b.")})
    pol.load_state_dict({x[2:]: y for x, y in best[1].items() if x.startswith("p.")})
    rB, mv = score("B", pick=True)
    pB = halves["B"]
    ok, reg = V.judge(pB, mv, 2)
    torch.save(best[1], a.out[:-5] + ".pt")
    np.save(a.out[:-5] + "_passB.npy", ok)
    res = {"arm": a.arm, "positions": int(n), "best_A": best[0], "B_pass_z2": rB,
           "B_regret": {s: float(reg[pB["set"] == s].mean()) for s in ("hard", "random")}, "history": hist,
           "seconds": time.time() - t0}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "history"}), flush=True)


if __name__ == "__main__":
    main()
