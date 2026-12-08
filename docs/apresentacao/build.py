"""The presentation page: docs/apresentacao/index.html from page.html and two official games of 5 Dec.

    python docs/apresentacao/build.py TRANSCRIPTS.zip      # the staff's zip with 2026-12-05/; ~5 min

The games are that run's 03 (our 2nd place, 1178 turns) and 05 (our 15th, dead at turn 400). For every turn our rider
plays, the page gets, as cell maps (experiments/mapview.py's levels, packed as there):

  win, ext, heads  what the networks read: net1's 15×15 window, the MLPs' 4×4 blocks of the board beyond it out to
                   distance 64, the 8 nearest other heads (as agents/mcts/fovea_root.py builds them)
  terr             the cells the leaf counts as ours (Voronoi: nearer our head than any other)
  own, opp         where a search went: the cells our rider and the simulated opponents entered, share of 800
                   iterations, log scale (experiments/2026-11-12-opponent-model/search_record.py: net1, the
                   P(straight) table with counting; one tree, without the MLP priors of the submitted agent)
  room, rooms, cut once nobody else can reach us: the region, its rooms (biconnected blocks) and the cut cells
                   between them (tron/standard/fill.py)

and per turn: net1's move probabilities, the 20 MLPs' mean (min-max), the root blend at that turn's k, the search's
root visits, the move played, territory, and once sealed the region and its two bounds. Flood fill, Voronoi of every
rider and the rotated window the page computes itself from the replayed board.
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
KEYS = ("win", "ext", "heads", "terr", "own", "opp", "room", "rooms", "cut", "mmus", "mmthem", "pvus", "pvthem")
SEARCH_ENTRY = "MCTS_NET_D"      # search_record's "counting": net1 + straight_staff_open.json + counting 20
BRS_SECONDS = 0.3                # mm_brs_fast's clock here (0.75 s in its games): the page says so


def plain_minimax(board, heads, heading, alive, me):
    """agents/minimax at our seat: the nearest opponent, the 3×3 values (our move × its reply) and the two riders'
    Voronoi cells in that reduced game (the others stand still as trail)."""
    from leafbench import voronoi

    from agents.minimax import search as M
    n = board.shape[0]
    opp = M.nearest_opponent(heads, alive, me, n)
    if opp is None:
        return None
    pair = [me, opp]
    state = (board.copy(), heads[pair].copy(), heading[pair].copy(), np.ones(2, np.bool_))
    values = [[int(M.evaluate(M.result(state, a, b))) for b in range(3)] for a in range(3)]
    owner = voronoi(state[0], state[1], state[3])[0]
    return opp, values, np.flatnonzero(owner.ravel() == 0), np.flatnonzero(owner.ravel() == 1)


def brs_line(board, heads, heading, alive, me):
    """mm_brs_fast's search at our seat for BRS_SECONDS: (depth reached, move, our principal line's cells, the
    replying opponents' cells, who replied). The line is read from its remembered best moves (_best, _child)."""
    import time

    from agents.mm_brs_fast import search as B
    from agents.mm_paranoid.search import first_safe_move, nearest_opponents
    from tron.standard.rules import step
    n = board.shape[0]
    team = nearest_opponents(heads, alive, me, n, len(alive))
    if not team:
        return None
    riders = [me, *team]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), np.bool_), np.zeros((0, 2), np.int32))
    B.base.deadline = time.perf_counter() + BRS_SECONDS
    best, reached = first_safe_move(board, heads, heading, me), 0
    B.clear()
    for depth in range(1, B.base.MAX_DEPTH + 1):
        try:
            best, value = B.search(state, depth)
        except B.base.OutOfTime:
            break
        reached = depth
        if abs(value) >= B.base.WIN:
            break
    # the line: from the root, our remembered move, then the opponents' remembered branch, and on
    b, hs, hd, al = board.copy(), heads[riders].astype(np.int32), heading[riders].astype(np.int8), np.ones(len(riders), np.bool_)
    us, them, who_all, node = [], [], [], 0
    for _ in range(max(reached, 1)):
        ours = int(B._best[node]) if node >= 0 else -1
        if ours < 0:
            break
        opp = int(B._child[node, ours])
        branch = int(B._best[opp]) if opp >= 0 else -1
        mv = np.zeros(len(riders), np.int32)
        mv[0] = ours
        for i in range(1, len(riders)):
            if al[i]:
                mv[i] = B._safe_move(b, hs, hd, i)
        who = -1
        if branch >= 0:
            k = branch // 3
            for i in range(1, len(riders)):
                if al[i]:
                    if k == 0:
                        who = i
                        break
                    k -= 1
            mv[who] = branch % 3
        step(b, hs, hd, al, np.full(len(riders), -1, np.int32), 0, mv)
        if al[0]:
            us.append(int(hs[0, 0]) * n + int(hs[0, 1]))
        if who > 0 and al[who]:
            them.append(int(hs[who, 0]) * n + int(hs[who, 1]))
            who_all.append(riders[who])
        if branch < 0 or not al[0]:
            break
        node = int(B._child[opp, branch])
    return reached, int(best), us, them, sorted(set(who_all))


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
    import search_record as SR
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
    owner16 = np.zeros((n, n), np.int16)                    # search_record's board: rider + 1 per cell
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    for i, (r, c) in enumerate(heads):
        owner16[r, c] = i + 1
    alive, death = np.ones(R, np.bool_), np.full(R, -1, np.int32)
    play._seats.clear()
    play._field.clear()
    forest = play.new_forest(1, play.CAPACITY, 0)
    counts = np.zeros((R, n * n), np.int32)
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
        else:
            b, hs, hd, al, _ = SR.view(owner16, heads, heading, alive, me)
            move, root = SR.one_search(SEARCH_ENTRY, b, hs, hd, al, forest, counts)
            maps["own"] = [tuple(x) for x in SR.levels(counts[0])]
            maps["opp"] = [tuple(x) for x in SR.levels(counts[1:len(hs)].sum(0))]
            row.update(visits=root, search=int(move))
            mm = plain_minimax(board, heads, heading, alive, me)
            if mm:
                opp, values, mine, theirs = mm
                maps["mmus"] = [(int(c), 8) for c in mine]
                maps["mmthem"] = [(int(c), 8) for c in theirs]
                row.update(mm_opp=int(opp), mm=values)
            line = brs_line(board, heads, heading, alive, me)
            if line:
                depth, move, us, them, who = line
                maps["pvus"] = [(c, 1 + min(7, i)) for i, c in enumerate(us)]
                maps["pvthem"] = [(c, 1 + min(7, i)) for i, c in enumerate(them)]
                row.update(brs_depth=depth, brs=move, brs_who=who)
        turns[t] = maps
        rows.append(row)
        t = nb_step(board, heads, heading, alive, death, t, mv[t])
        for i in np.flatnonzero(alive):
            owner16[heads[i, 0], heads[i, 1]] = i + 1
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
    data["straight"] = {k: table[k] for k in ("decisions", "wall_buckets", "table", "markov")}
    from agents.mcts import sharp
    data["k"] = dict(ramp=list(sharp.RAMP), open=sharp.K_OPEN, late=sharp.K_LATE)
    data["brs_seconds"] = BRS_SECONDS
    packed = base64.b64encode(gzip.compress(np.asarray(stream, np.uint16).astype("<u2").tobytes(), 9)).decode()
    return data, packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?", help="the transcripts; without it, the page is rebuilt from --cache")
    ap.add_argument("--cache", default=str(HERE / "dados.json.gz"), help="the computed data (kept out of git)")
    a = ap.parse_args()
    cache = Path(a.cache)
    if a.zip:
        data, packed = compute(a.zip)
        cache.write_bytes(gzip.compress(json.dumps(dict(data=data, packed=packed)).encode(), 6))
    saved = json.loads(gzip.decompress(cache.read_bytes()))
    data, packed = saved["data"], saved["packed"]
    for v in data.values():
        if isinstance(v, dict) and "rows" in v:
            for r in v["rows"]:
                r["sealed"] = "region" in r
    page = (HERE / "page.html").read_text()
    out = (page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
               .replace("<!--PACK-->", packed))
    (HERE / "index.html").write_text(out)
    print("index.html", round(len(out) / 1e6, 2), "MB;",
          {k: (v["ranks"][v["us"]], v["sealed_at"], len(v["rows"])) for k, v in data.items()
           if isinstance(v, dict) and "us" in v})


if __name__ == "__main__":
    main()
