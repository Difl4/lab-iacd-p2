"""The joint CNN's leaf features for the student's round 2 (19 Nov): for every sample row of a student sample file
(samples.py's or build_branches.py's), 11 numbers read from the wall model (walls.py: run5's forecast + the wall
head) run at a root STALE turns before the row's turn, over the rider's reachable cells at the row's position. At play
the CNN runs on every turn's root (19 Nov, Tiago; cadence.py: a GPU once per position, or one CPU core every ~1.6
moves), so a leaf's maps are as old as its depth below the root: STALE is drawn from the measured node depths
(depths.stale_pmf: the measured depths spread over their bins, plus 0 or 1 turn of CPU lag), restricted per row to the values whose
root falls on the 10-turn grid (one CNN run per 10 turns per game, as the map store keeps them). The realised
distribution is saved (stale) and checked in test_leaf_feats.py.

  region   P(final region is ours) summed over the reachable cells, / free cells x riders alive
  dead     P(dead space) summed, / free cells        open   P(open-game trail) summed, / free cells
  f_h      our forecast share at each horizon (10, 30, 100, 300, end) summed, / free cells x riders alive
  lost_k   the cut head's expected loss at 10, 30, 100 turns, averaged over the reachable cells

and the same 11 for the row's three sibling children (child_states, as student.Games'; zeros where one is missing),
for the sibling loss. Maps never stored: each game's CNN runs once per 10 turns while its rows are done.

    python leaf_feats.py SAMPLES.npz GAMES_DIR OUT.npz [--model walls_run1/model.pt]
        -> feats (N, 11) float16, kids (N, 3, 11) float16, stale (N,) int8 (row turn - root turn)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from numba import njit

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]

from deps import root_cnn_train  # noqa: E402
T = root_cnn_train()
from depths import stale_pmf  # noqa: E402
import walls as Wm  # noqa: E402
from cutgate import position  # noqa: E402

H = os.path.expanduser("~/lab-iacd-data")
NF = 11
GRID = 10


def draw_stale(turns, rng):
    """(N,) int: per row a staleness k <= turn with (turn - k) on the GRID, drawn from depths.stale_pmf() restricted to
    those k (a row too early for any gets its whole turn: the root is turn 0)."""
    p = stale_pmf()
    out = np.empty(len(turns), np.int64)
    for j, t in enumerate(np.asarray(turns, np.int64)):
        ks = np.arange(t % GRID, min(t, len(p) - 1) + 1, GRID)
        w = p[ks]
        out[j] = rng.choice(ks, p=w / w.sum()) if w.sum() > 0 else ks[-1]
    return out


@njit(cache=True)
def reach_sums(board, r0, c0, maps, alive_n):
    """BFS over the free cells reachable from (r0, c0); the 11 features from maps (11, n, n) float32 in [0, 1]."""
    n = board.shape[0]
    seen = np.zeros((n, n), np.bool_)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    tail, head = 0, 0
    sums = np.zeros(11)
    dr = (-1, 1, 0, 0)
    dc = (0, 0, -1, 1)
    for k in range(4):
        r, c = (r0 + dr[k]) % n, (c0 + dc[k]) % n
        if board[r, c] == 0 and not seen[r, c]:
            seen[r, c] = True
            qr[tail] = r; qc[tail] = c; tail += 1
    while head < tail:
        r, c = qr[head], qc[head]
        head += 1
        for j in range(11):
            sums[j] += maps[j, r, c]
        for k in range(4):
            a, b = (r + dr[k]) % n, (c + dc[k]) % n
            if board[a, b] == 0 and not seen[a, b]:
                seen[a, b] = True
                qr[tail] = a; qc[tail] = b; tail += 1
    free = 0
    for r in range(n):
        for c in range(n):
            if board[r, c] == 0:
                free += 1
    free = max(free, 1)
    out = np.zeros(11, np.float32)
    out[0] = sums[0] / free * alive_n
    out[1] = sums[1] / free
    out[2] = sums[2] / free
    for h in range(5):
        out[3 + h] = sums[3 + h] / free * alive_n
    nr = max(tail, 1)
    for k in range(3):
        out[8 + k] = sums[8 + k] / nr
    return out


def child_states(d, t, i):
    """student.Games.child_states on the game file's arrays (that module's `train` clashes with the root CNN's):
    per move of rider i at t, (board, heads, alive) one turn on with the others' real moves, or None."""
    from tron.encoding import DC, DR, TURN
    heads_all, heading_all, alive_all, lg = d["heads"], d["heading"], d["alive"], d["laid"]
    if t >= len(heads_all) - 1:
        return None
    n = lg.shape[0]
    board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
    heads, heading, alive = heads_all[t].astype(np.int64), heading_all[t].astype(np.int64), alive_all[t]
    nh, nal = heads_all[t + 1], alive_all[t + 1]
    b, ch, ca = board.copy(), heads.copy(), alive.copy()
    taken = set()
    for j in np.flatnonzero(alive):
        if j == i:
            continue
        if nal[j]:
            b[nh[j, 0], nh[j, 1]] = 1
            ch[j] = nh[j]
            taken.add((int(nh[j, 0]), int(nh[j, 1])))
        else:
            ca[j] = False
    out = []
    for m in range(3):
        h = (int(heading[i]) + int(TURN[m])) % 4
        r, c = (int(heads[i, 0]) + int(DR[h])) % n, (int(heads[i, 1]) + int(DC[h])) % n
        if board[r, c] or (r, c) in taken:
            out.append(None)
            continue
        b2, h2 = b.copy(), ch.copy()
        b2[r, c] = 1
        h2[i] = (r, c)
        out.append((b2, h2, ca))
    return out


def cnn_maps(d, t0s, model, batch=4):
    """{t0: (R, 11, n, n) float32} for the given 10-turn roots."""
    alive = d["alive"]
    R = alive.shape[1]
    out = {}
    t0s = sorted(t0s)
    for k in range(0, len(t0s), batch):
        ts = t0s[k:k + batch]
        x, xn, base, _, alv = (v.to("cuda") for v in T.batch_tensors([position(d, t) for t in ts], T.N))
        with torch.no_grad():
            fl, wl = model(x, xn, base, alv)
            pw = torch.softmax(wl, 1)
            pf = torch.softmax(fl, 1)[:, :R]
            lost = torch.sigmoid(model.forecast.cut[:, :, 0::2])
            m = torch.cat([pw[:, :R, None], pw[:, None, R + 1].expand(-1, R, -1, -1)[:, :, None],
                           pw[:, None, R].expand(-1, R, -1, -1)[:, :, None], pf, lost], 2).float().cpu().numpy()
        for j, t in enumerate(ts):
            out[t] = m[j]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("samples")
    ap.add_argument("games")
    ap.add_argument("out")
    ap.add_argument("--model", default=H + "/student/walls_run1/model.pt")
    ap.add_argument("--siblings", action="store_true", help="also the three children of rows with search statistics")
    a = ap.parse_args()
    s = np.load(a.samples)
    game, turn, rider = s["game"], s["turn"], s["rider"]
    policy = (s["kind"] == 2) | ((s["kind"] == -1) & (s["iterations"] >= 800))
    ids = list(s["games"])
    N = len(game)
    stale = draw_stale(turn, np.random.default_rng(0))
    feats = np.zeros((N, NF), np.float16)
    kids = np.zeros((N, 3, NF), np.float16)
    state = torch.load(H + "/rootcnn/run5_cut_race/run5_29079/step_29079.pt", map_location="cuda")
    T.heads_of(state)
    model = Wm.Net(T.N, 32).cuda().eval()
    model.load_state_dict(torch.load(a.model, map_location="cuda"))
    order = np.argsort(game, kind="stable")
    bounds = np.flatnonzero(np.diff(game[order])) + 1
    for n_g, rows in enumerate(np.split(order, bounds)):
        k = int(game[rows[0]])
        path = Path(a.games) / f"{ids[k]}.npz"
        d = dict(np.load(path))
        t0 = {int(j): int(turn[j]) - int(stale[j]) for j in rows}
        maps = cnn_maps(d, set(t0.values()), model)
        lg = d["laid"]
        for j in rows:
            t, i = int(turn[j]), int(rider[j])
            al = d["alive"][min(t, len(d["alive"]) - 1)]
            board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
            hd = d["heads"][min(t, len(d["heads"]) - 1)]
            m = maps[t0[j]][i]
            feats[j] = reach_sums(board, int(hd[i, 0]), int(hd[i, 1]), m, float(al.sum()))
            if a.siblings and policy[j]:
                st = child_states(d, t, i)
                if st is not None:
                    for c, x in enumerate(st):
                        if x is not None:
                            b2, h2, a2 = x
                            kids[j, c] = reach_sums(b2.astype(np.uint8), int(h2[i, 0]), int(h2[i, 1]), m, float(a2.sum()))
        if n_g % 25 == 0:
            print(f"{n_g + 1} games, {rows[-1]} last row", flush=True)
    np.savez(a.out, feats=feats, kids=kids, stale=stale.astype(np.int8))
    print("DONE", N, "rows")


if __name__ == "__main__":
    main()
