"""Does the wall model's expected final area at a leaf predict the real outcome beyond the territory facts (19 Nov)?
For positions of stored games (rider i open at t): the wall model (walls.py) run at a root `drift` turns earlier (0-20:
as stale as a search's root context plus its depth), our reachable cells at t by an exact flood fill, and from
them: expected final area (P(our region) summed over the cells we still reach), expected dead space and open frontier
in reach (both summed), each over the free cells; and the same network's territory forecast read the same way (our
share at each horizon summed over the reachable cells, the cut head's expected losses averaged over them). Ridge fits on training games of the final place among the riders
alive at t: the 12 territory facts alone, and facts + the three wall features; mean squared error on test games.

    python area_test.py --model walls_run1/model.pt [--positions 3000]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]

from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
import walls as Wm  # noqa: E402
from agents.mcts.value import BASIC, value_features  # noqa: E402
from cutgate import position  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")


def reach(board, r, c):
    n = board.shape[0]
    seen = np.zeros_like(board, dtype=bool)
    stack = [(r, c)]
    while stack:
        a, b = stack.pop()
        for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            x, y = (a + da) % n, (b + db) % n
            if not board[x, y] and not seen[x, y]:
                seen[x, y] = True
                stack.append((x, y))
    return seen


def rows(split, n_pos, model, rng):
    files = [p for p in sorted(Path(H, "rootcnn/games").glob("*.npz"))
             if (int(np.load(p)["seed"]) % 10 == 0) == (split == "test") and int(np.load(p)["seed"]) % 10 != 1]
    X0, X1, y = [], [], []
    while len(y) < n_pos:
        d = dict(np.load(files[rng.integers(len(files))]))
        T_ = len(d["alive"]) - 1
        t = int(rng.integers(30, max(31, T_ - 5)))
        al = d["alive"][t]
        if al.sum() < 3:
            continue
        i = int(rng.choice(np.flatnonzero(al)))
        lg = d["laid"]
        board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
        heads = d["heads"][t].astype(np.int32)
        if nb_isolated(board, heads, al.copy(), i):
            continue
        t0 = max(0, t - int(rng.integers(0, 21)))
        pos = position(d, t0)
        x, xn, base, _, alv = (v.to("cuda") for v in T.batch_tensors([pos], T.N))
        with torch.no_grad():
            fl, wl = model(x, xn, base, alv)
            p = torch.softmax(wl[0], 0).cpu().numpy()                        # (R + 2, n, n)
            fp = torch.softmax(fl, 1)[0, i].cpu().numpy()                    # (H, n, n): forecast share of rider i
            lost = torch.sigmoid(model.forecast.cut[0, i, 0::2]).cpu().numpy()  # (3, n, n): cells lost at 10/30/100
        R = al.shape[0]
        m = reach(board, int(heads[i, 0]), int(heads[i, 1]))
        free = max(1, int((board == 0).sum()))
        wall = [p[i][m].sum() / free * al.sum(), p[R + 1][m].sum() / free, p[R][m].sum() / free]
        nm = max(1, int(m.sum()))
        fore = [fp[h][m].sum() / free * al.sum() for h in range(fp.shape[0])] + [lost[k][m].sum() / nm for k in range(3)]
        f = value_features(board, heads, al.copy(), i, BASIC)
        final = d["final"]
        better = ((final < final[i]) & al).sum() + 0.5 * (((final == final[i]) & al).sum() - 1)
        y.append((al.sum() - 1 - better) / (al.sum() - 1))
        X0.append(f); X1.append(np.concatenate([f, wall, fore]))
    return np.array(X0), np.array(X1), np.array(y)


def ridge(Xtr, ytr, Xte, lam=1e-3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=H + "/student/walls_run1/model.pt")
    ap.add_argument("--positions", type=int, default=3000)
    a = ap.parse_args()
    Wm.T.DEVICE = "cuda"
    state = torch.load(H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt", map_location="cuda")
    T.heads_of(state)
    model = Wm.Net(T.N, 32).cuda().eval()
    model.load_state_dict(torch.load(a.model, map_location="cuda"))
    rng = np.random.default_rng(0)
    tr = rows("train", a.positions, model, rng)
    te = rows("test", a.positions // 2, model, rng)
    out = {"train": len(tr[2]), "test": len(te[2])}
    F, Wc, Fc = slice(0, BASIC), slice(BASIC, BASIC + 3), slice(BASIC + 3, None)
    sets = {"territory score alone": [slice(0, 1)], "facts": [F], "walls alone": [Wc], "forecast alone": [Fc],
            "facts + walls": [F, Wc], "facts + forecast": [F, Fc], "facts + walls + forecast": [F, Wc, Fc]}
    for name, cols in sets.items():
        Xtr = np.concatenate([tr[1][:, c] for c in cols], 1); Xte = np.concatenate([te[1][:, c] for c in cols], 1)
        out[name] = round(float(((np.clip(ridge(Xtr, tr[2], Xte), 0, 1) - te[2]) ** 2).mean()), 5)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
