"""What each part of the submitted agent sees, turn by turn, for our rider in a real official game
(experiments/mapview.py's maps):

  win    the 15×15 window around the head: net1's whole input, and the MLPs' first input
  ext    the board beyond it, in 4×4 blocks out to distance 64, as the MLPs read it (darker = fuller)
  heads  the 8 nearest other heads, the MLPs' third input
  terr   the cells the leaf counts as ours: nearer our head than any other (Voronoi)
  room   once no other rider can reach us: the region the solver fills

and, in each turn's note, the move probabilities of net1, the deployed MLP (seed 0), the mean of the 20 seeds (and
their spread), the root prior the agent blends from net1 and the mean (sharp.k_at), and the move played.

    python agent_view.py TRANSCRIPTS.zip GAME [--team the-gummy-bears] [--repo PATH] [--out DIR]
      # -> results/view_<date>_<id>.json + .npz, and _numbers.npz: each turn's probabilities (~0.05 s a turn)
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOVES = ("em frente", "esquerda", "direita")      # tron.encoding: 0 forward, 1 left, 2 right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("game")
    ap.add_argument("--team", default="the-gummy-bears")
    ap.add_argument("--repo", default=str(HERE.parents[1]), help="the code to load the agent from")
    ap.add_argument("--out", default=str(HERE / "results"), help="the folder the recording goes to")
    a = ap.parse_args()
    sys.path[:0] = [a.repo, str(HERE.parent), str(Path(a.repo) / "experiments" / "2026-11-08-board-variants")]
    from leafbench import voronoi
    from mapview import levels_of, save

    from agents.mcts import fovea_root, play, sharp
    from agents.mcts.optimized import nb_net_input, nb_net_policy
    from data.import_games import parse_transcript
    from tron.optimized.fill import nb_isolated, nb_region
    from tron.optimized.rules import nb_step

    seeds = sharp.seeds()
    net1 = play.net("MCTS_NET")
    g = parse_transcript(zipfile.ZipFile(a.zip).read(a.game).decode())
    teams, n = g["teams"], g["size"]
    R, me = len(teams), teams.index(a.team)
    mv = np.asarray(g["moves"], np.int32)
    starts = np.asarray(g["starts"])
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive, death = np.ones(R, np.bool_), np.full(R, -1, np.int32)
    pt = lambda v: f"{v:.2f}".replace(".", ",")          # Portuguese decimals
    turns, t, sealed_at = {}, 0, None
    nums = {k: [] for k in ("turn", "p_net", "each", "mean", "k", "prior", "played", "terr", "sealed")}
    while t < len(mv) and alive[me] and alive.sum() > 1:
        place, f, s = fovea_root.frame_of(int(heads[me, 0]), int(heads[me, 1]), int(heading[me]))
        x = nb_net_input(board, heads, heading, alive, me, fovea_root.CROP)
        xm = fovea_root.inputs(board, heads, heading, alive, me, x)
        p_net = nb_net_policy(net1[0], nb_net_input(board, heads, heading, alive, me, net1[1]))
        each = np.array([fovea_root.policy(w, xm) for w in seeds])
        mean = fovea_root.policy(seeds, xm)
        k = sharp.k_at(t, sharp.K_OPEN, sharp.K_LATE)
        prior = fovea_root.blend(p_net, mean, k)
        coarse, _ = fovea_root.exterior_and_heads(board, heads, heading, alive, me)
        block = fovea_root.BAND_IDX[place]                       # each board cell's block in our frame, -1 outside
        ext = np.where(block >= 0, coarse[np.maximum(block, 0)], 0.0)
        win = ((np.abs(f) <= fovea_root.CROP // 2) & (np.abs(s) <= fovea_root.CROP // 2)).astype(float)
        others = [j for j in np.flatnonzero(alive) if j != me]
        cells = heads[others, 0] * n + heads[others, 1]
        near = np.zeros(n * n)
        near[cells[np.argsort(np.abs(f[cells]) + np.abs(s[cells]), kind="stable")[:fovea_root.K]]] = 1
        owner = voronoi(board, heads, alive)[0]
        maps = {"win": levels_of(win, top=1), "ext": levels_of(ext, top=1, floor=0.02),
                "heads": levels_of(near, top=1), "terr": levels_of((owner == me).astype(float), top=1)}
        sealed = nb_isolated(board, heads, alive, me)
        if sealed:
            sealed_at = t if sealed_at is None else sealed_at
            maps["room"] = levels_of(nb_region(board, heads[me, 0], heads[me, 1]).astype(float), top=1)
        played = int(mv[t][me])
        row = lambda name, p, extra="": (f"<tr><td>{name}</td>" + "".join(
            f"<td{' class=pick' if m == played else ''}>{pt(p[m])}</td>" for m in range(3)) + f"<td>{extra}</td></tr>")
        lo, hi = each.min(0), each.max(0)
        note = (f"<b>turno {t}</b> · território (o que a folha conta): <b>{int((owner == me).sum())}</b> células"
                + (f" · <b>isolado</b> desde o turno {sealed_at}: o solver enche {len(maps['room'])} células"
                   if sealed else "")
                + "<table class=probs><tr><th></th>" + "".join(f"<th>{m}</th>" for m in MOVES) + "<th></th></tr>"
                + row("net1", p_net) + row("MLP submetida até hoje (semente 0)", each[0])
                + row("média das 20 sementes", mean, "<span class=muted>mín–máx: " + ", ".join(
                    f"{pt(lo[m])}–{pt(hi[m])}" for m in range(3)) + "</span>")
                + row(f"a raiz da procura (k = {pt(k)})", prior) + "</table>"
                + f"jogada feita: <b>{MOVES[played]}</b>")
        turns[t] = dict(maps=maps, note=note)
        for key, v in (("turn", t), ("p_net", p_net), ("each", each), ("mean", mean), ("k", k), ("prior", prior),
                       ("played", played), ("terr", int((owner == me).sum())), ("sealed", bool(sealed))):
            nums[key].append(v)
        t = nb_step(board, heads, heading, alive, death, t, mv[t])
        if t % 100 == 0:
            print(a.game, t, flush=True)
    pal = ["#2f6fd6", "#138d90", "#c43f8e", "#8a4fc4", "#7a4a2a", "#4d8c2f", "#b35c00", "#5a6acf", "#9c3d54",
           "#2b8a6e", "#a07a00", "#6b4fa0", "#3f7fbf", "#bf5f3f", "#5f9f3f", "#8f6f4f"]
    game = dict(n=n, starts=starts.tolist(), moves=mv.tolist(),
                colour={i: ("var(--us)" if i == me else pal[i % len(pal)]) for i in range(R)},
                names={i: teams[i] for i in range(R)}, subject=me, source=a.game,
                ranks=[float(r) for r in g["ranks"]])
    out = Path(a.out) / f"view_{a.game.replace('/', '_').replace('.txt', '')}"
    out.parent.mkdir(exist_ok=True)
    save(out, game, ["win", "ext", "heads", "terr", "room"], turns)
    np.savez_compressed(f"{out}_numbers.npz", **{k: np.asarray(v) for k, v in nums.items()})   # the notes' numbers
    print("written", out, len(turns), "turns")


if __name__ == "__main__":
    main()
