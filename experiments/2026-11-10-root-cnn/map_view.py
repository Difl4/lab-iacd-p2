"""What the root CNN thinks about one rider, turn by turn, in a real game (experiments/mapview.py's maps): the
forecast's share of each cell that will be the rider's 30 turns on, the cut head's chance that a cell of its
territory will have been lost by then and the line it expects to close it, and what happened (the cells really lost
by then, labels.cut, as the cut head was trained on).

    python map_view.py MODEL.pt TRANSCRIPTS.zip GAME [--team the-gummy-bears] [--last 400] [--every 1]
      # -> results/view_<model>_<date>_<id>.json + .npz      (CPU: ~0.3 s a turn)
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE.parent), str(HERE.parent / "2026-11-08-board-variants"), str(HERE)]
import train as T  # noqa: E402
from labels import cut  # noqa: E402
from leafbench import voronoi  # noqa: E402
from mapview import levels_of, save  # noqa: E402

from data.import_games import parse_transcript  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

K = 1                      # T.HORIZONS[1] = 30 turns; T.CUT_K[1] = 30 turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("zip")
    ap.add_argument("game")
    ap.add_argument("--team", default="the-gummy-bears")
    ap.add_argument("--last", type=int, default=400)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(4)
    state = torch.load(a.model, map_location="cpu")
    T.heads_of(state)
    model = T.Forecast(T.N, 32)
    model.load_state_dict(state)
    model.eval()
    g = parse_transcript(zipfile.ZipFile(a.zip).read(a.game).decode())
    teams, n = g["teams"], g["size"]
    R, me = len(teams), teams.index(a.team)
    mv = np.asarray(g["moves"], np.int32)
    starts = np.asarray(g["starts"])
    # the whole game first: laid (turn each cell was taken, -1 free), heads and alive per turn, for labels.cut
    board = np.zeros((n, n), np.uint8)
    who = np.full((n, n), -1, np.int8)
    laid = np.full((n, n), -1, np.int32)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    for i, (r, c) in enumerate(heads):
        who[r, c], laid[r, c] = i, 0
    alive, death = np.ones(R, np.bool_), np.full(R, -1, np.int32)
    H, A, S = [heads.copy()], [alive.copy()], [(board.copy(), who.copy(), heading.copy())]
    for t in range(len(mv)):
        if alive.sum() <= 1:
            break
        was = alive.copy()
        nb_step(board, heads, heading, alive, death, t, mv[t])
        for i in np.flatnonzero(was):
            r, c = heads[i]
            if who[r, c] < 0:
                who[r, c], laid[r, c] = i, t + 1
        H.append(heads.copy())
        A.append(alive.copy())
        S.append((board.copy(), who.copy(), heading.copy()))
    H, A = np.stack(H), np.stack(A)
    turns = {}
    todo = [t for t in range(1, min(a.last, len(S) - 1), a.every) if A[t, me]]
    for b in range(0, len(todo), 4):
        batch = []
        for t in todo[b:b + 4]:
            bd, wh, hd = S[t]
            owner = voronoi(bd, H[t].astype(np.int32), A[t])[0].astype(np.int8)
            batch.append(dict(owner=owner, trail=wh, heads=H[t].astype(np.int64), heading=hd.astype(np.int64),
                              alive=A[t], target=np.zeros((len(T.HORIZONS), n, n), np.int8)))
        x, xn, base, _, alive_t = T.batch_tensors(batch, T.N)
        with torch.no_grad():
            p = torch.softmax(model(x, xn, base, alive_t), 1).numpy()
            ct = None if model.cut is None else torch.sigmoid(model.cut).numpy()
        for j, t in enumerate(todo[b:b + 4]):
            own = batch[j]["owner"] == me
            share = p[j, me, K]
            maps = {"now": levels_of(own.astype(float), top=1), "f30": levels_of(share, top=1, floor=0.05)}
            note = f"agora: {int(own.sum())} células nossas; a previsão para daqui a 30 turnos: {share.sum():.0f}"
            u = min(t + T.CUT_K[K], len(H) - 1)
            if not A[u, me]:
                u = t + int(np.argmin(A[t:u + 1, me])) - 1
            lost, _ = cut(laid, t, u, H[t, me].astype(np.int64), H[u, me].astype(np.int64), own)
            maps["real"] = levels_of(lost.astype(float), top=1)
            if ct is not None:
                pl = ct[j, me, 2 * K] * own
                maps["lost"] = levels_of(pl, top=1, floor=0.1)
                maps["line"] = levels_of(ct[j, me, 2 * K + 1], top=1, floor=0.25)
                note += (f"; a cabeça de corte espera perder <b>{pl.sum():.0f}</b> delas em 30 turnos "
                         f"(perderam-se de facto <b>{int(lost.sum())}</b>)")
            else:
                note += f" (perderam-se de facto {int(lost.sum())} em 30 turnos)"
            turns[t] = dict(maps=maps, note=note)
        print(a.game, todo[b], flush=True)
    pal = ["#2f6fd6", "#138d90", "#c43f8e", "#8a4fc4", "#7a4a2a", "#4d8c2f", "#b35c00", "#5a6acf", "#9c3d54",
           "#2b8a6e", "#a07a00", "#6b4fa0", "#3f7fbf", "#bf5f3f", "#5f9f3f", "#8f6f4f"]
    game = dict(n=n, starts=starts.tolist(), moves=mv[:len(S) - 1].tolist(),
                colour={i: ("var(--us)" if i == me else pal[i % len(pal)]) for i in range(R)},
                names={i: teams[i] for i in range(R)}, subject=me, source=a.game,
                ranks=[float(x) for x in g["ranks"]], model=Path(a.model).stem)
    out = HERE / "results" / f"view_{Path(a.model).stem}_{a.game.replace('/', '_').replace('.txt', '')}"
    save(out, game, ["now", "f30", "lost", "line", "real"], turns)
    print("written", out, len(turns))


if __name__ == "__main__":
    main()
