"""The presentation page: docs/apresentacao/index.html from page.html and two official games of 5 Dec.

    python docs/apresentacao/build.py TRANSCRIPTS.zip      # the staff's zip with 2026-12-05/; ~5 min

The games are that run's 03 (our 2nd place, 1178 turns) and 05 (our 15th, dead at turn 400). For every turn our rider
plays, the page gets, as cell maps (experiments/mapview.py's levels, packed as there):

  win, ext, heads  what the networks read: net1's 15×15 window, the MLPs' 4×4 blocks of the board beyond it out to
                   distance 64, the 8 nearest other heads (as agents/mcts/fovea_root.py builds them)
  terr             the cells the leaf counts as ours (Voronoi: nearer our head than any other)
  room, rooms, cut once nobody else can reach us: the region, its rooms (biconnected blocks) and the cut cells
                   between them (tron/standard/fill.py)

and per turn: net1's move probabilities, the 20 MLPs' mean (min-max), the root blend at that turn's k, the
move played, territory, and once sealed the region and its two bounds. Flood fill, Voronoi of every rider and the
rotated window the page computes itself from the replayed board.

The games of the sections that explain one agent (baselines, minimax, BRS, MCTS) are played by that agent:
jogos.py makes them into jogos/*.json.gz, and every build adds them to the page.
"""
import argparse
import base64
import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "experiments" / "2026-11-08-board-variants"),
                str(ROOT / "experiments" / "2026-11-12-opponent-model")]

GAMES = {"bom": "2026-12-05/03.txt", "mau": "2026-12-05/05.txt"}
TEAM = "the-gummy-bears"
KEYS = ("win", "ext", "heads", "terr", "own", "opp", "room", "rooms", "cut", "mmus", "mmthem", "pvus", "pvthem")   # the page reads keys by index


def rooms_of(board, r, c):
    """The sealed region's rooms: (cells by room index, cut cells, colour bound, room-tree bound)."""
    from tron.encoding import DC, DR
    from tron.standard.fill import _biconnected, _colour_ub, _room_tree, region
    n = board.shape[0]
    mask = region(board, r, c)
    rows, cols = np.nonzero(mask)
    m = len(rows)
    if m == 0:
        return {}, [], 0, 0
    index = np.full(board.shape, -1, np.int64)
    index[rows, cols] = np.arange(m)
    index[r, c] = m
    row, col = [int(x) for x in rows] + [int(r)], [int(x) for x in cols] + [int(c)]
    even = [(row[v] + col[v]) % 2 == 0 for v in range(m + 1)]

    def neighbours(v):
        return [int(w) for k in range(4) if (w := index[(row[v] + DR[k]) % n, (col[v] + DC[k]) % n]) >= 0]

    blocks, cut = _biconnected(m, neighbours, m + 1)
    big = sorted(range(len(blocks)), key=lambda b: -len(blocks[b]))
    level = {b: 1 + (i % 8) for i, b in enumerate(big)}
    cells = {}
    for b, block in enumerate(blocks):
        for v in block:
            if v < m:
                cells[row[v] * n + col[v]] = level[b]
    cuts = [row[v] * n + col[v] for v in range(m) if cut[v]]
    return cells, cuts, _colour_ub(m, sum(even[:m])), _room_tree(blocks, cut, m, even)


def one_game(text):
    from leafbench import voronoi
    from mapview import levels_of

    from agents.mcts import fovea_root, play, sharp
    from agents.mcts.optimized import nb_net_input, nb_net_policy
    from data.import_games import parse_transcript
    from tron.optimized.fill import nb_isolated
    from tron.optimized.rules import nb_step

    g = parse_transcript(text)
    teams, n = g["teams"], g["size"]
    R, me = len(teams), teams.index(TEAM)
    mv = np.asarray(g["moves"], np.int32)
    starts = np.asarray(g["starts"])
    seeds, net1 = sharp.seeds(), play.net("MCTS_NET")
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive, death = np.ones(R, np.bool_), np.full(R, -1, np.int32)
    turns, rows, t, sealed_at = {}, [], 0, None
    r3 = lambda p: [round(float(v), 3) for v in p]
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
        block = fovea_root.BAND_IDX[place]
        ext = np.where(block >= 0, coarse[np.maximum(block, 0)], 0.0)
        win = ((np.abs(f) <= fovea_root.CROP // 2) & (np.abs(s) <= fovea_root.CROP // 2)).astype(float)
        others = [j for j in np.flatnonzero(alive) if j != me]
        hc = heads[others, 0] * n + heads[others, 1]
        near = np.zeros(n * n)
        near[hc[np.argsort(np.abs(f[hc]) + np.abs(s[hc]), kind="stable")[:fovea_root.K]]] = 1
        terr = voronoi(board, heads, alive)[0] == me
        maps = {"win": levels_of(win, top=1), "ext": levels_of(ext, top=1, floor=0.02),
                "heads": levels_of(near, top=1), "terr": levels_of(terr.astype(float), top=1)}
        row = dict(net=r3(p_net), mean=r3(mean), lo=r3(each.min(0)), hi=r3(each.max(0)), k=round(float(k), 3),
                   prior=r3(prior), played=int(mv[t][me]), terr=int(terr.sum()), alive=int(alive.sum()), sealed=False)
        sealed = bool(nb_isolated(board, heads, alive, me))
        if sealed:
            sealed_at = t if sealed_at is None else sealed_at
            cells, cuts, colour, tree = rooms_of(board, int(heads[me, 0]), int(heads[me, 1]))
            maps["room"] = [(c, 8) for c in cells]
            maps["rooms"] = list(cells.items())
            maps["cut"] = [(c, 8) for c in cuts]
            row.update(sealed=True, region=len(cells), colour=int(colour), tree=int(tree))
        turns[t] = maps
        rows.append(row)
        t = nb_step(board, heads, heading, alive, death, t, mv[t])
        if t % 100 == 0:
            print("  turn", t, flush=True)
    game = dict(n=n, starts=starts.tolist(), moves=mv.tolist())
    return game, turns, dict(teams=teams, ranks=[float(r) for r in g["ranks"]], us=me, sealed_at=sealed_at,
                             turns=len(mv), rows=rows, seed=g["seed"])


def pack_maps(turns, stream):
    """{turn: {key: [(cell, level)]}} -> [[turn, key index, offset, length]] into `stream` (mapview._pack)."""
    from mapview import _pack
    index = []
    for t in sorted(turns):
        for j, key in enumerate(KEYS):
            cells = turns[t].get(key)
            if cells:
                off, length = _pack(cells, stream)
                index.append([t, j, off, length])
    return index


def days_of(z):
    """Every day of the weekly runs in the zip: [day, our place in each game (None when we did not play), riders]."""
    from data.import_games import parse_transcript
    out = {}
    for name in sorted(x for x in z.namelist() if x.endswith(".txt")):
        g = parse_transcript(z.read(name).decode())
        day = out.setdefault(name.split("/")[0], [[], len(g["teams"])])
        day[0].append(float(g["ranks"][g["teams"].index(TEAM)]) if TEAM in g["teams"] else None)
    return [[d, ranks, riders] for d, (ranks, riders) in out.items()]


def compute(zip_path):
    from mapview import _replay
    z = zipfile.ZipFile(zip_path)
    data, stream = {"keys": list(KEYS)}, []
    for name, path in GAMES.items():
        print(name, path, flush=True)
        game, turns, info = one_game(z.read(path).decode())
        steps = _replay(game)
        n = game["n"]
        info.update(n=n, starts=[int(r) * n + int(c) for r, c, _ in game["starts"]],
                    heading=[int(h) for *_, h in game["starts"]], steps=steps, index=pack_maps(turns, stream))
        data[name] = info
    table = json.loads((ROOT / "agents" / "mcts" / "weights" / "straight_staff_open.json").read_text())
    data["dias"] = days_of(z)
    data["straight"] = {k: table[k] for k in ("decisions", "wall_buckets", "table", "markov")}
    from agents.mcts import sharp
    data["k"] = dict(ramp=list(sharp.RAMP), open=sharp.K_OPEN, late=sharp.K_LATE)
    packed = base64.b64encode(gzip.compress(np.asarray(stream, np.uint16).astype("<u2").tobytes(), 9)).decode()
    return data, packed


def with_games(data, packed):
    """The official games' data plus jogos/*.json.gz (jogos.py), whose maps are packed after the official ones."""
    from mapview import _replay
    stream = np.frombuffer(gzip.decompress(base64.b64decode(packed)), "<u2").astype(np.int64).tolist()
    for path in sorted((HERE / "jogos").glob("*.json.gz")):
        rec = json.loads(gzip.decompress(path.read_bytes()))
        n = rec["n"]
        game = dict(n=n, starts=rec["starts"], moves=rec["moves"])
        turns = {int(t): {k: [tuple(x) for x in v] for k, v in m.items()} for t, m in rec["turns"].items()}
        data[path.name.removesuffix(".json.gz")] = dict(teams=rec["teams"], us=0, place=rec["place"], sealed_at=rec["sealed_at"],
                                 turns=len(rec["moves"]), rows=rec["rows"], seed=rec["seed"], n=n,
                                 starts=[int(r) * n + int(c) for r, c, _ in rec["starts"]],
                                 heading=[int(h) for *_, h in rec["starts"]], steps=_replay(game),
                                 index=pack_maps(turns, stream), seconds=rec["seconds"], agree=rec.get("agree"))
    packed = base64.b64encode(gzip.compress(np.asarray(stream, np.uint16).astype("<u2").tobytes(), 9)).decode()
    return data, packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?", help="the transcripts; without it, the page is rebuilt from --cache")
    ap.add_argument("--dias", action="store_true", help="with the zip: recompute only the days of the weekly runs (§12)")
    ap.add_argument("--cache", default=str(HERE / "dados.json.gz"), help="the computed data (kept out of git)")
    a = ap.parse_args()
    cache = Path(a.cache)
    if a.zip and a.dias:
        saved = json.loads(gzip.decompress(cache.read_bytes()))
        saved["data"]["dias"] = days_of(zipfile.ZipFile(a.zip))
        cache.write_bytes(gzip.compress(json.dumps(saved).encode(), 6))
    elif a.zip:
        data, packed = compute(a.zip)
        cache.write_bytes(gzip.compress(json.dumps(dict(data=data, packed=packed)).encode(), 6))
    saved = json.loads(gzip.decompress(cache.read_bytes()))
    data, packed = saved["data"], saved["packed"]
    for v in data.values():
        if isinstance(v, dict) and "rows" in v:
            for r in v["rows"]:
                r["sealed"] = "region" in r
    data, packed = with_games(data, packed)
    trees = HERE / "arvores.json.gz"         # arvores.py: the iterations of §8-10, step by step
    if trees.exists():
        data["arvores"] = json.loads(gzip.decompress(trees.read_bytes()))
    page = (HERE / "page.html").read_text()
    out = (page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
               .replace("<!--PACK-->", packed))
    (HERE / "index.html").write_text(out)
    print("index.html", round(len(out) / 1e6, 2), "MB;",
          {k: (v["ranks"][v["us"]] if "ranks" in v else v["place"], v["sealed_at"], len(v["rows"]))
           for k, v in data.items() if isinstance(v, dict) and "us" in v})


if __name__ == "__main__":
    main()
