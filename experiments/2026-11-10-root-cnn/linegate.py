"""Does the cut head's line channel point at the cells that close the seal? Scored on the cases of cutgate.

    python linegate.py MODEL.pt [--games FOLDER] [--every 20] [--limit N] [--out results/linegate_X.json]

For every case (a rider that loses >= 20 cells of its territory by t + k; cutgate.looked), the line is what
labels.cut names: the cells filled between t and t + k that must be crossed from the rider's side to reach the lost
cells — the seal itself. Per case, the AUC of a per-cell score ranking the line cells above the other candidate cells:
the free cells at t (all), the free cells the rider can reach at t (cells far outside its reach are easy negatives),
and the reachable cells within NEAR steps of its head (the honest set: nearness alone is a strong ranker). Scores: the net's line channel at the case's horizon, its lost channel on the same cells (does
the net tell the seal from what it seals?), and the steps from the rider's head (nearer first; a seal is often the
rider's own trail). Mean over cases per horizon with a 95% interval resampling games (cutgate.mean_ci).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402
import cutgate as C  # noqa: E402
from labels import cut, reach  # noqa: E402

NEAR = 15                 # the third candidate set: cells within this many steps of the rider's head (a seal is mostly
                          # the rider's own trail, so nearness alone ranks the line well; here it is held fixed)


def line_auc(score, line, candidates):
    """P(a line cell scores above another candidate cell), ties 0.5; nan without a line cell among the candidates."""
    pos, neg = score[line & candidates], score[candidates & ~line]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return C.above(pos, neg)


def cases_with_lines(g, every):
    """(t, k, rider, line) for each case of the game, the line recomputed from the labels."""
    laid, heads, alive = g["laid"], g["heads"], g["alive"]
    last = heads.shape[0] - 1
    out = []
    for t, k, i, ev in C.looked(g, every):
        if ev is None:
            continue
        u = min(t + k, last)
        if not alive[u, i]:
            u = t + int(np.argmin(alive[t:u + 1, i])) - 1
        _, line = cut(laid, t, u, heads[t, i].astype(np.int64), heads[u, i].astype(np.int64), g["vor"][t // 10] == i)
        out.append((t, k, i, line))
    return out


def score_game(path, model, every):
    g = dict(np.load(path))
    cases = cases_with_lines(g, every)
    by_turn = {}
    for t, k, i, line in cases:
        by_turn.setdefault(t, []).append((k, i, line))
    rows = []
    turns = sorted(by_turn)
    board0 = g["laid"] >= 0
    for b in range(0, len(turns), 8):
        batch = [C.position(g, t) for t in turns[b:b + 8]]
        x, xn, base, _, alive = (v.to(T.DEVICE) for v in T.batch_tensors(batch, T.N))
        with torch.no_grad():
            model(x, xn, base, alive)
            head = model.cut.cpu().numpy()
        for j, t in enumerate(turns[b:b + 8]):
            board = (board0 & (g["laid"] <= t)).astype(np.uint8)
            free = board == 0
            for k, i, line in by_turn[t]:
                h = g["heads"][t, i].astype(np.int64)
                can = reach(board, h) & free
                d = C.steps(board, h).astype(np.float64)
                lg_lost, lg_line = head[j, i, 2 * T.CUT_K.index(k)], head[j, i, 2 * T.CUT_K.index(k) + 1]
                row = dict(game=int(g["seed"]), t=t, k=k, rider=i, line=int(line.sum()), free=int(free.sum()), reach=int(can.sum()),
                           near=int((can & (d <= NEAR)).sum()))
                near = can & (d <= NEAR)
                for cand_name, cand in (("free", free), ("reach", can), (f"near{NEAR}", near)):
                    row[f"line channel/{cand_name}"] = line_auc(lg_line, line, cand)
                    row[f"lost channel/{cand_name}"] = line_auc(lg_lost, line, cand)
                    row[f"nearness/{cand_name}"] = line_auc(-d, line, cand)
                rows.append(row)
    return rows


def report(rows):
    rng = np.random.default_rng(0)
    keys = [k for k in rows[0] if "/" in k]
    for k in T.CUT_K:
        sel = [r for r in rows if r["k"] == k]
        if not sel:
            continue
        print(f"horizon {k}: {len(sel)} cases, line {np.median([r['line'] for r in sel]):.0f} cells (median), "
              f"candidates free {np.median([r['free'] for r in sel]):.0f} / in reach {np.median([r['reach'] for r in sel]):.0f}"
              f" / near {np.median([r['near'] for r in sel]):.0f}")
        games = np.array([r["game"] for r in sel])
        for key in keys:
            m, (lo, hi), n = C.mean_ci(games, np.array([r[key] for r in sel], float), rng)
            print(f"   {key:22s} AUC {m:.3f} [{lo:.3f}, {hi:.3f}]  (n = {n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--games", default=str(Path.home() / "lab-iacd-data" / "rootcnn" / "games"))
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(HERE / "results" / "linegate.json"))
    ap.add_argument("--report", help="print the tables of a results file and stop")
    a = ap.parse_args()
    if a.report:
        report(json.load(open(a.report)))
        return
    T.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    (name, model), = C.load_models([a.model])
    if not bool(model.labels[1]):                       # the cut head flag saved with the net; model.cut exists after a forward
        sys.exit("this net has no cut head")
    paths = [p for p in sorted(Path(a.games).glob("*.npz")) if int(np.load(p)["seed"]) % 10 == 0][:a.limit]
    rows = []
    for n, p in enumerate(paths):
        rows.extend(score_game(p, model, a.every))
        print(f"{n + 1}/{len(paths)} games, {len(rows)} cases", flush=True)
    Path(a.out).write_text(json.dumps(dict(model=name, games=len(paths), every=a.every, rows=rows)))
    report(rows)


if __name__ == "__main__":
    main()
