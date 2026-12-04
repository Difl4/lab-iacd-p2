"""What the search's opponent models expect in a real official game, turn by turn, against what happened: for each
turn of ours, the next D turns are played SAMPLES times with our real moves and the opponents drawn from
(a) the search's table (straight_staff_open.json, nb_opponent_moves_net, as measure.py draws them) and
(b) the cheap move model of ../2026-11-24-opponent-direction (features.cheap_moves, model_v3.json's weights).
Recorded per turn (experiments/mapview.py's maps):

  tab     cells the table's opponents entered in the D turns, share of the SAMPLES lines
  dir     the same with the direction model
  real    cells the real opponents entered in those D turns
  over    cells we hold (strictly nearer than every opponent) on at least half of the table's boards D turns later
          but not on the real board: what the table credits us that a real opponent took or contested

and a note: our cells D turns later on the real board, and on average on each model's boards.

    python forecast_view.py TRANSCRIPTS.zip GAME [--d 10] [--samples 32] [--model model_v3.json] [--last 400]
      # GAME as in the zip (2026-11-21/01.txt) -> results/view_<date>_<id>.json + .npz
Runs with PYTHONPATH at a checkout of the margin branch (margin_agent.patch: agents.mcts.optimized as on 24 Nov).
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parent / "2026-11-24-opponent-direction")]
from mapview import levels_of, save  # noqa: E402
from measure import bfs  # noqa: E402

from agents.mcts import play as P  # noqa: E402
from agents.mcts.optimized import nb_opponent_moves_net  # noqa: E402
from agents.mcts.standard import read_table  # noqa: E402
from data.import_games import parse_transcript  # noqa: E402
from features import cheap_moves  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

US = "the-gummy-bears"


def ours(board, heads, alive, me):
    """Cells we reach strictly before every opponent (flat bool)."""
    mine = np.zeros(alive.shape[0], np.bool_)
    mine[me] = True
    du, do = bfs(board, heads, alive, mine), bfs(board, heads, alive, ~mine)
    return ((du > 0) & ((do < 0) | (du < do))).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("game")
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--model", default=str(Path.home() / "lab-iacd-data/oppdir/model_v3.json"))
    ap.add_argument("--last", type=int, default=400)
    a = ap.parse_args()
    g = parse_transcript(zipfile.ZipFile(a.zip).read(a.game).decode())
    T, n = g["teams"], g["size"]
    k, me = len(T), T.index(US)
    mv = g["moves"].astype(np.int32)
    table = read_table(Path(P.__file__).parent / "weights" / "straight_staff_open.json")
    W = P._no_weights()
    OW = np.array(json.loads(open(a.model).read())["w"], np.float64)
    board = np.zeros((n, n), np.uint8)
    heads = g["starts"][:, :2].astype(np.int32).copy()
    heading = g["starts"][:, 2].astype(np.int32).copy()
    board[heads[:, 0], heads[:, 1]] = 1
    alive, death = np.ones(k, np.bool_), np.full(k, -1, np.int32)
    states, runs, sides = [(board.copy(), heads.copy(), heading.copy(), alive.copy())], [np.zeros(k, np.int32)], [np.zeros(k, np.int32)]
    for t in range(min(len(mv), a.last + a.d)):
        sides.append(np.where(mv[t] != 0, mv[t], sides[-1]).astype(np.int32))
        runs.append(np.where(mv[t] == 0, runs[-1] + 1, 0).astype(np.int32))
        nb_step(board, heads, heading, alive, death, t, mv[t])
        states.append((board.copy(), heads.copy(), heading.copy(), alive.copy()))
        if not alive[me] or alive.sum() <= 1:
            break
    turns = {}
    for t0 in range(1, min(a.last, len(states) - a.d)):
        b0, h0, g0, a0 = states[t0]
        bD, hD, _, aD = states[t0 + a.d]
        if not aD[me]:
            break
        if not ours(b0, h0, a0, me).any() or ours(b0, h0, a0, me).sum() == (b0 == 0).sum():
            continue                                    # nothing contested
        real = np.zeros(n * n)
        for d in range(1, a.d + 1):
            bd, hd, _, ad = states[t0 + d]
            for i in np.flatnonzero(ad):
                if i != me:
                    real[hd[i, 0] * n + hd[i, 1]] = 1
        real_ours = ours(bD, hD, aD, me)
        maps, note = {"real": levels_of(real, top=1)}, {}
        rng = np.array([hash((a.game, t0)) & 0xFFFFFFFFFFFF], np.uint64)
        prev = (mv[t0 - 1] != 0).astype(np.int32)
        for key in ("tab", "dir"):
            seen, held, cells = np.zeros(n * n), np.zeros(n * n), []
            for s in range(a.samples):
                b, h, hg, al = b0.copy(), h0.copy(), g0.copy(), a0.copy()
                de, om = np.full(k, -1, np.int32), np.zeros(k, np.int64)
                pv, ls, rn = prev.copy(), sides[t0].copy(), runs[t0].copy()
                hit = np.zeros(n * n, np.bool_)
                for d in range(1, a.d + 1):
                    if not al[me]:
                        break
                    if key == "dir":
                        cheap_moves(b, h, hg, al, me, rng, om, OW, pv, ls, rn)
                    else:
                        nb_opponent_moves_net(b, h, hg, al, me, rng, om, W, 1, -1, np.zeros(k, np.bool_), table, pv)
                    step = om.astype(np.int32)
                    step[me] = mv[t0 + d - 1][me]
                    pv = (step != 0).astype(np.int32)
                    ls = np.where(step != 0, step, ls).astype(np.int32)
                    rn = np.where(step == 0, rn + 1, 0).astype(np.int32)
                    nb_step(b, h, hg, al, de, t0 + d - 1, step)
                    for i in np.flatnonzero(al):
                        if i != me:
                            hit[h[i, 0] * n + h[i, 1]] = True
                seen += hit
                if al[me]:
                    o = ours(b, h, al, me)
                    held += o
                    cells.append(int(o.sum()))
            maps[key] = levels_of(seen / a.samples, top=1, floor=1 / a.samples)
            note[key] = np.mean(cells) if cells else float("nan")
            if key == "tab":
                maps["over"] = levels_of(((held / a.samples >= 0.5) & ~real_ours).astype(float), top=1)
        note["real"] = int(real_ours.sum())
        turns[t0] = dict(maps=maps, note=(
            f"daqui a {a.d} turnos, as nossas células (mais perto de nós do que de qualquer adversário): "
            f"<b>{note['real']}</b> no tabuleiro real; {note['tab']:.0f} em média com os adversários da tabela; "
            f"{note['dir']:.0f} com o modelo de direção"))
        if t0 % 50 == 0:
            print(a.game, t0, note, flush=True)
    pal = ["#2f6fd6", "#138d90", "#c43f8e", "#8a4fc4", "#7a4a2a", "#4d8c2f", "#b35c00", "#5a6acf", "#9c3d54",
           "#2b8a6e", "#a07a00", "#6b4fa0", "#3f7fbf", "#bf5f3f", "#5f9f3f", "#8f6f4f"]
    colour = {i: ("var(--us)" if i == me else pal[i % len(pal)]) for i in range(k)}
    game = dict(n=n, starts=np.asarray(g["starts"]).tolist(), moves=mv[:len(states) - 1].tolist(), colour=colour,
                names={i: T[i] for i in range(k)}, subject=me, source=a.game, ranks=[float(x) for x in g["ranks"]], d=a.d,
                samples=a.samples)
    out = HERE / "results" / ("view_" + a.game.replace("/", "_").replace(".txt", ""))
    save(out, game, ["tab", "dir", "real", "over"], turns)
    print("written", out, len(turns), "turns")


if __name__ == "__main__":
    main()
