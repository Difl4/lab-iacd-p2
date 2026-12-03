"""LEARNING CURVE copy of teach_ft.py (2 Dec): --frac keeps that share of the TRAIN blunder rows (subsample --sub-seed);
the held-out set is fixed, and each pass's per-row held-out escape hits go to OUT.json for paired comparisons.
Teach the deployed MLP the validated blunders (30 Nov): fine-tune fovea_u4_drift on its own training data (finetune.py's
old rows: 100 pool games, value targets) plus the blunder rows (teach_rows.py), each pushed toward its escaping
move(s) (cross-entropy to the escape distribution, LAM x).  Held out: the blunders of games with crc32(game) % 5 == 0.
Reported before and after each pass: the reference set (A/B, t < 100 and >= 100) and, on held-out blunders, the MLP's
probability of the blunder move and the share whose top legal move is an escape.  Writes OUT.npz (fovea_root format).
usage: teach_ft.py OUT.npz ROWS.npz [--passes 3 --lam 1 --lr 3e-4 --rep 20]"""
import argparse, sys, time, zlib
import numpy as np
import torch
sys.path.insert(0, "/home/tiago/lab-iacd-data/opening_closed")
import finetune as FN
FT, SS, FOV = FN.FT, FN.SS, FN.FOV


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("rows")
    ap.add_argument("--passes", type=int, default=3); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--rep", type=int, default=20, help="blunder rows per old batch (sampled with replacement)")
    ap.add_argument("--games-file", default=None, help="train on these game paths (e.g. a merge.py games.txt) instead of the pool's first --games")
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--sub-seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=0, help="torch + batch order seed (0 = teach_ft.py's)")
    ap.add_argument("--labels", default=None, help="a relabelled copy of the games (relabel.py, e.g. relabel3200b): its visits and q")
    a = ap.parse_args(); torch.manual_seed(a.train_seed); rng = np.random.default_rng(a.train_seed); t0 = time.time()
    from pathlib import Path
    paths = Path(a.games_file).read_text().split() if a.games_file else Path(FOV.parent / "curve" / "split", "pool.txt").read_text().split()[:a.games]
    X, visits, value, pmask = FT.load_games(paths, str(FOV / "data_u4_drift"), None, "cpu", a.labels)
    vis, qv = visits[:, :3], visits[:, 3:]
    ok = vis >= 10; z = np.where(ok, qv, -np.inf); z = z - np.where(ok.any(1, keepdims=True), z.max(1, keepdims=True), 0)
    ww = np.where(ok, np.exp(z / 0.01), 0.0); single = ok.sum(1) < 2
    tgt = np.where(single[:, None], vis / np.maximum(1, vis.sum(1, keepdims=True)), ww / np.maximum(1e-12, ww.sum(1, keepdims=True)))
    tp = torch.as_tensor(tgt, dtype=torch.float32); M = torch.as_tensor(pmask)
    Z = np.load(a.rows); BX = Z["X"].astype(np.float32); BE = Z["esc"].astype(np.float32); BM = Z["made"].astype(np.int64)
    held = np.array([zlib.crc32(str(g).encode()) % 5 == 0 for g in Z["game"]]); tr = np.flatnonzero(~held); te = np.flatnonzero(held)
    tr_all = len(tr); tr = np.sort(np.random.default_rng(1000 + a.sub_seed).choice(tr, int(round(a.frac * len(tr))), replace=False)); hits = {}
    print(f"old rows {len(tgt)}; blunder rows {len(BX)} ({len(tr)} of {tr_all} train (frac {a.frac}, sub-seed {a.sub_seed}), {len(te)} held out) ({time.time() - t0:.0f} s)", flush=True)
    halves = {h: SS.load_positions(str(FOV.parent / "refset"), h) for h in ("A", "B")}
    rx = {h: torch.as_tensor(FT.ref_inputs(p, FN.PARTS)) for h, p in halves.items()}
    net, pol = FN.build(FN.BASE)
    opt = torch.optim.Adam(list(net.parameters()) + list(pol.parameters()), lr=a.lr)
    legal = BE > 0                                   # escapes are legal; the blunder move too
    legal[np.arange(len(BM)), BM] = True

    @torch.no_grad()
    def report(tag):
        out = []
        for h in ("A", "B"):
            p = halves[h]; lg = pol(net(rx[h])).numpy(); hit = np.where(p["legal"], lg, -1e9).argmax(1) == p["reference"]
            e = p["turn"] < 100
            out.append(f"ref{h} t<100 {hit[e].mean():.3f} t>=100 {hit[~e].mean():.3f}")
        for name, ix in (("held-out", te), ("train", tr)):
            if len(ix) == 0: continue
            lg = pol(net(torch.as_tensor(BX[ix]))).numpy(); lg = np.where(legal[ix], lg, -1e9)
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            if name == "held-out": hits[tag] = (BE[ix][np.arange(len(ix)), p.argmax(1)] > 0).astype(int).tolist()
            out.append(f"{name} blunders: p(blunder move) {p[np.arange(len(ix)), BM[ix]].mean():.3f}, top move an escape {np.mean(BE[ix][np.arange(len(ix)), p.argmax(1)] > 0):.3f}")
        print(f"{tag}: " + " | ".join(out) + f" ({time.time() - t0:.0f} s)", flush=True)

    report("base")
    nb = len(tgt) // 1024
    for ep in range(a.passes):
        order = rng.permutation(len(tgt))
        for bi in range(nb):
            idx = torch.as_tensor(order[bi * 1024:(bi + 1) * 1024])
            lo = net(FT.batch(X, idx, FN.PARTS))
            loss = -((tp[idx] * torch.log_softmax(pol(lo), 1)).sum(1) * M[idx]).sum() / M[idx].sum().clamp(min=1)
            if len(tr):
                j = rng.choice(tr, a.rep)
                lb = torch.log_softmax(pol(net(torch.as_tensor(BX[j]))), 1)
                loss = loss - a.lam * (torch.as_tensor(BE[j]) * lb).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        report(f"pass {ep + 1}")
    import json; json.dump({"frac": a.frac, "sub_seed": a.sub_seed, "train_seed": a.train_seed, "n_train": int(len(tr)), "held_out": te.tolist(), "hits": hits}, open(a.out[:-4] + ".json", "w"))
    FN.export(net, pol, a.out); print("wrote", a.out)


if __name__ == "__main__":
    main()
