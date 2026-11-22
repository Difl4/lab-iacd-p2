"""Gate criterion 1 (18 Nov): does a leaf value rank sibling moves like the search's own values (q of 800+-iteration
searches) on held-out positions (the test split, never trained on)? For each position with at least two moves of at
least 30 visits: the children of those moves (student.Games.child_states: the others' real moves, ours replaced),
scored by the territory leaf and by the student (agents.mcts.student, the root's frame and context, as in a
search); both centred within the position, then correlated with the centred q. The student passes when its
correlation is at least territory's.

    python gate_q.py WEIGHTS.npz [--positions 3000]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
H = os.path.expanduser("~/lab-iacd-data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--samples", default=H + "/wbnet/samples.npz")
    ap.add_argument("--context", default=H + "/student/ctx_run5")
    ap.add_argument("--min-range", type=float, nargs="+", default=[0.0, 0.03, 0.05, 0.1],
                    help="also report on the positions whose q range over the moves is at least this (most are search noise)")
    a = ap.parse_args()
    import student as ST
    from agents.mcts import student as S
    from agents.mcts.optimized import nb_leaf_value
    with np.load(a.samples) as f:          # into memory once: each d[key] of an open npz re-reads the whole array
        d = {k: f[k] for k in ("games", "game", "turn", "rider", "visits", "q", "kind", "iterations", "split")}
    have = {p.stem for p in Path(a.context).glob("*.npz")}
    policy = (d["kind"] == 2) | ((d["kind"] == -1) & (d["iterations"] >= 800))
    ok = (d["visits"] >= ST.SIB_VISITS).sum(1) >= 2
    gid = d["games"]
    in_ctx = np.isin(d["game"], [k for k, g in enumerate(gid) if g in have])
    cand = np.flatnonzero((d["split"] == 0) & policy & ok & in_ctx)
    pick = np.random.default_rng(0).permutation(cand)
    used = sorted(set(d["game"][pick[: a.positions * 3]].tolist()))
    games = ST.Games(H + "/rootcnn/games", [gid[k] for k in used], a.context, "u4", False)
    where = {k: n for n, k in enumerate(used)}
    ws = [S.load_student(p) for p in a.weights]
    names = ["territory"] + [Path(p).stem for p in a.weights]
    rows = {name: [] for name in names}          # per position: (centred values, centred q, q range)
    n = 0
    for j in pick:
        if n >= a.positions:
            break
        k, t, i = where.get(int(d["game"][j])), int(d["turn"][j]), int(d["rider"][j])
        if k is None:
            continue
        st = games.child_states(k, t, i)
        if st is None:
            continue
        frame, kids = st
        live = [m for m in range(3) if kids[m] is not None and d["visits"][j][m] >= ST.SIB_VISITS]
        if len(live) < 2:
            continue
        g = games.g[k]
        lg = g["laid_grid"]
        root = ((lg >= 0) & (lg <= t)).reshape(128, 128).astype(np.uint8)
        alive0 = g["alive"][t].copy()
        n0 = int(alive0.sum())
        q = np.array([float(d["q"][j][m]) for m in live])
        qr = float(q.max() - q.min())
        q -= q.mean()
        tv = np.array([nb_leaf_value(kids[m][0], kids[m][1].astype(np.int32), kids[m][3].copy(), alive0, i, n0)
                       for m in live])
        rows["territory"].append((tv - tv.mean(), q, qr))
        ctx = games.ctx[k][min(t // 10, len(games.ctx[k]) - 1), i].astype(np.float32)
        place = S.frame_place(*frame)
        for p, w in zip(a.weights, ws):
            base = S.root_base(root, place, ctx, w)
            sv = np.array([S.student_value(kids[m][0], root, kids[m][1].astype(np.int32), kids[m][2].astype(np.int8),
                                           kids[m][3].copy(), i, n0, place, base, w) for m in live])
            rows[Path(p).stem].append((sv - sv.mean(), q, qr))
        n += 1
    for lo in a.min_range:
        out = {"min_q_range": lo}
        for name in names:
            keep = [(x, y) for x, y, r in rows[name] if r >= lo]
            out["positions"] = len(keep)
            if len(keep) >= 30:
                x = np.concatenate([k[0] for k in keep]); y = np.concatenate([k[1] for k in keep])
                out[name] = round(float(np.corrcoef(x, y)[0, 1]), 4)
                out[name + "_best"] = round(float(np.mean([np.argmax(k[0]) == np.argmax(k[1]) for k in keep])), 3)
        print(json.dumps(out))


if __name__ == "__main__":
    main()
