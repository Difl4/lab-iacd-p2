"""Does a net trained on small boards still judge positions on the big board? Positions from stored games (no
search, no clock): for every living rider at sampled turns, the net's value against the rider's real final place
among the riders then alive, and its policy at "trap choices" (one move leads into a small region while another keeps
a large one). The same measures on 32x32 self-play games give the reference.

  value: mean abs error, correlation with the real place; baseline = place by territory (cells reached first)
  traps: share of trap choices where the net's top move is the small-region one; mean prior on small-region moves
  splits: game phase (share of the game played) and distance to the nearest living opponent head

    python xfer_check.py NET --big 300 --small DIR [--turns 6] [--out OUT.json]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

import game as G  # noqa: F401  (puts the team code on the path)
import selfplay as S
from net import frames
from tron import archive
from tron.encoding import DR, DC, TURN
from tron.optimized.fill import nb_region
from tron.standard.features import territory


def places_by(score, among):
    """Each rider's place among `among` by a score (higher = better): (riders below + half the ties) / (count - 1)."""
    idx = np.flatnonzero(among); out = np.full(len(score), np.nan)
    for i in idx:
        o = idx[idx != i]
        out[i] = ((score[o] < score[i]).sum() + 0.5 * (score[o] == score[i]).sum()) / max(1, len(o))
    return out


def region_after(board, head, hd, m):
    n = board.shape[0]; d = (hd + TURN[m]) % 4
    r, c = (head[0] + DR[d]) % n, (head[1] + DC[d]) % n
    if board[r, c]:
        return 0
    return int(nb_region(board, r, c).sum())


def nearest(heads, alive, i, n):
    best = 10**9
    for j in np.flatnonzero(alive):
        if j == i: continue
        dr = abs(int(heads[i, 0]) - int(heads[j, 0])); dc = abs(int(heads[i, 1]) - int(heads[j, 1]))
        best = min(best, min(dr, n - dr) + min(dc, n - dc))
    return best


def evaluate(net, dev, board, heads, heading, alive, target, phase, rec, active=None, visits=None):
    """alive: the riders on the board (as the net sees them); active: the ones evaluated (default alive)."""
    n = board.shape[0]; idx = np.flatnonzero(alive if active is None else active)
    if len(idx) < 2: return
    T = lambda a: torch.as_tensor(a[None], device=dev)      # noqa: E731
    with torch.no_grad():
        x, _ = frames(T(board), T(heads), T(heading.astype(np.int64)), T(alive), torch.zeros(len(idx), dtype=torch.long, device=dev),
                      torch.as_tensor(idx, device=dev))
        logits, v = net(x)[:2]
        p = torch.softmax(logits.float(), 1).cpu().numpy(); v = v.float().cpu().numpy()
    terr = np.array(territory(board, heads, alive), float)
    tb = places_by(terr, alive)
    for k, i in enumerate(idx):
        regs = [region_after(board, heads[i], int(heading[i]), m) for m in range(3)]
        big, small = max(regs), [m for m in range(3) if regs[m] * 4 <= max(regs) and regs[m] < 100]
        trap = big >= 200 and len(small) > 0 and any(regs[m] >= 200 for m in range(3))
        rec.append(dict(v=float(v[k]), t=float(target[i]), terr=float(tb[i]), phase=phase, near=nearest(heads, alive, i, n),
                        alive=int(len(idx)), trap=bool(trap), top_small=bool(trap and int(p[k].argmax()) in small),
                        p_small=float(p[k][small].sum()) if trap else np.nan,
                        pol_ce=float(-(visits[i] / visits[i].sum() * np.log(np.clip(p[k], 1e-9, 1))).sum())
                        if visits is not None and visits[i].sum() > 0 else np.nan))


def big_games(net, dev, count, turns, rng, rec, size=128):
    rows = [r for r in archive.index() if r["size"] == size and r.get("obstacles") is None]
    rows = [rows[i] for i in rng.choice(len(rows), min(count, len(rows)), replace=False)]
    for gi, row in enumerate(rows):
        g = archive.load(row["id"])
        if g["obstacles"] is not None: continue
        moves, st = g["moves"], g["starts"]; R = st.shape[0]; n = size
        ranks = np.array(row["ranks"], float)                     # 1 = won
        board = np.zeros((n, n), np.uint8); heads = st[:, :2].astype(np.int32).copy(); heading = st[:, 2].astype(np.int8).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(R, np.bool_); death = np.full(R, -1, np.int32); sealed = np.zeros(R, np.bool_)
        Tn = len(moves); pick = set(rng.choice(np.arange(5, max(6, Tn - 1)), min(turns, max(1, Tn - 6)), replace=False).tolist())
        t = 0
        for turn in range(Tn):
            if turn in pick:
                evaluate(net, dev, board.copy(), heads.copy(), heading.copy(), alive.copy(), places_by(-ranks, alive), turn / Tn, rec)
            t = G.step_active(board, heads, heading, alive, sealed, death, t, moves[turn].astype(np.int32))
            if alive.sum() < 2: break
        print(f"big {gi + 1}/{len(rows)}: {len(rec)} rows", file=sys.stderr, flush=True)


def small_games(net, dev, d, count, turns, rng, rec):
    import train as TR
    files = sorted(Path(d).glob("*.npz"))
    files = [files[i] for i in rng.choice(len(files), min(count, len(files)), replace=False)]
    for f in files:
        z = np.load(f); n = int(z["size"]); T = len(z["bits"])
        if T < 8: continue
        g = {k: z[k] for k in ("death", "alive", "sealed")}
        for t in rng.choice(np.arange(2, T), min(turns, T - 2), replace=False):
            board = np.unpackbits(z["bits"][t])[: n * n].reshape(n, n)
            al = z["alive"][t] & ~z["sealed"][t]
            target = G.places(z["death"], z["alive"][t])
            vis = z["visits"][t].astype(float) if ("full" not in z.files or z["full"][t]) else None
            evaluate(net, dev, board, z["heads"][t].astype(np.int32), z["heading"][t].astype(np.int8), z["alive"][t].copy(),
                     target, t / T, rec, active=al, visits=vis)


def summary(rec):
    v = np.array([r["v"] for r in rec]); t = np.array([r["t"] for r in rec]); tb = np.array([r["terr"] for r in rec])
    ok = np.isfinite(t)
    out = {"rows": int(ok.sum()), "net_abs": float(np.abs(v - t)[ok].mean()), "net_corr": float(np.corrcoef(v[ok], t[ok])[0, 1]),
           "terr_abs": float(np.abs(tb - t)[ok].mean()), "terr_corr": float(np.corrcoef(tb[ok], t[ok])[0, 1])}
    for name, key, edges in (("phase", "phase", [0, .25, .5, .75, 1.01]), ("near", "near", [0, 10, 20, 40, 10**9])):
        x = np.array([r[key] for r in rec])
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = ok & (x >= lo) & (x < hi)
            if m.sum() > 30:
                out[f"{name}_{lo}_{hi}"] = {"rows": int(m.sum()), "net_corr": round(float(np.corrcoef(v[m], t[m])[0, 1]), 3),
                                            "terr_corr": round(float(np.corrcoef(tb[m], t[m])[0, 1]), 3)}
    pc = np.array([r["pol_ce"] for r in rec], float)
    out["pol_ce"] = float(np.nanmean(pc)) if np.isfinite(pc).any() else None
    out["pol_rows"] = int(np.isfinite(pc).sum())
    tr = [r for r in rec if r["trap"]]
    out["traps"] = {"n": len(tr), "top_small": float(np.mean([r["top_small"] for r in tr])) if tr else None,
                    "p_small": float(np.mean([r["p_small"] for r in tr])) if tr else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("--big", type=int, default=300); ap.add_argument("--small", default=None)
    ap.add_argument("--small-games", type=int, default=400); ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--size", type=int, default=128); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = S.load_net(a.net, dev); rng = np.random.default_rng(0); res = {"net": a.net}
    if a.small:
        rec = []; small_games(net, dev, a.small, a.small_games, a.turns, rng, rec); res["small"] = summary(rec)
        print(json.dumps({"small": res["small"]}), flush=True)
    if a.big:
        rec = []; big_games(net, dev, a.big, a.turns, rng, rec, a.size); res["big"] = summary(rec)
        print(json.dumps({"big": res["big"]}), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
