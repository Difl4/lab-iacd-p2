"""Iterations of the MCTS written down step by step, for the animated trees of sections 8-10: every comparison the
selection makes, every network output, every opponent's draw, the territory at the leaf and the update of each node.

    uv run python docs/apresentacao/arvores.py      # -> docs/apresentacao/arvores.json.gz (build.py puts it in the page)

One position per section, from that section's game (jogos/*.json.gz), searched by that section's variant:

  ucb     §8, the MCTS before the networks: UCB1 (a move never tried first), every simulated opponent choosing at random
          among its free moves
  tabela  §9, play()'s defaults without the MLPs: PUCT with net1's priors at every node, the opponents by the
          P(straight) table moved by what each one was seen to do this game (counted from turn 0, as play() counts)
  redes   §10, the submitted agent (agents.mcts.sharp): at the fresh root net1 blended with the mean of the twenty MLPs
          at that turn's k, below it the foveated MLP (optimized.nb_fovea_prior), the opponents as in tabela

`trace` is optimized.nb_search_net's loop (one worker, the territory leaf) in Python around the compiled pieces, so it
draws the same random numbers in the same order: test_apresentacao_arvores.py checks that its tree is nb_search_net's.
The submitted agent searches one tree with 8 workers; the trace is one worker, so it shows no virtual loss.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]

GAME = {"ucb": "acaso", "tabela": "mcts", "redes": "redes"}
WARM = 50          # iterations before the ones written down: a tree a few levels deep, small enough to draw
TRACED = 3
CROP = 21           # the board around our head that the page draws (odd: our head in the middle)


def territory_owner(board, heads, alive):
    """optimized.nb_territory's fill with each cell's owner kept: (counts, owner), owner -1 unreached or a wall, -2 a
    tie. The same order of the same queue, so the counts are nb_territory's (checked where it is used)."""
    from tron.encoding import DC, DR
    n = board.shape[0]
    dist = np.where(board != 0, -2, -1).astype(np.int64)
    owner = np.full((n, n), -1, np.int64)
    counts = np.zeros(len(alive), np.int64)
    queue = []
    for i in range(len(alive)):
        if alive[i]:
            r, c = int(heads[i, 0]), int(heads[i, 1])
            if dist[r, c] != 0:
                dist[r, c], owner[r, c] = 0, i
            else:
                owner[r, c] = -2
            queue.append((r, c))
    k = 0
    while k < len(queue):
        r, c = queue[k]
        k += 1
        d, o = dist[r, c] + 1, owner[r, c]
        for h in range(4):
            nr, nc = (r + DR[h]) % n, (c + DC[h]) % n
            x = dist[nr, nc]
            if x == -1:
                dist[nr, nc], owner[nr, nc] = d, o
                if o >= 0:
                    counts[o] += 1
                queue.append((nr, nc))
            elif x == d and owner[nr, nc] != o:
                if owner[nr, nc] >= 0:
                    counts[owner[nr, nc]] -= 1
                owner[nr, nc] = -2
    return counts, owner


def free_moves(board, heads, heading, i):
    from tron.encoding import DC, DR, TURN
    n = board.shape[0]
    return [m for m in range(3)
            if board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                     (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]


def trace(tree, board, heads, heading, alive, iterations, weights, crop, puct, straight=None, prev=None, fovea=None,
          base=None, record_from=None):
    """nb_search_net(tree, board, heads, heading, alive, 0, iterations, weights, crop, puct, 0, straight=straight,
    prev=prev, fovea=fovea) for one worker, with the iterations from record_from on written down as lists of events
    (the page's steps). base: the table before each rider's shift, to show both."""
    from agents.mcts.optimized import (NODES, ITERATIONS, nb_death_value, nb_fovea_prior, nb_leaf_value,
                                       nb_net_input, nb_net_policy, nb_select, nb_select_puct, nb_uniform,
                                       nb_wall_bucket)
    from tron.optimized.features import nb_territory
    from tron.optimized.rules import nb_step
    child, visits, value, meta, rng, prior = tree
    capacity = child.shape[0]
    R = len(alive)
    n0 = int(alive.sum())
    n = board.shape[0]
    b, hd, hg, al = board.copy(), heads.copy(), heading.copy(), alive.copy()
    death = np.full(R, -1, np.int32)
    moves = np.zeros(R, np.int32)
    root_prev = np.zeros(R, np.int32) if prev is None else np.asarray(prev, np.int32)
    pv = root_prev.copy()
    explore = __import__("agents.mcts.optimized", fromlist=["EXPLORE"]).EXPLORE
    out = []
    for it in range(iterations):
        rec = record_from is not None and it >= record_from
        ev = []
        b[:] = board
        hd[:] = heads
        hg[:] = heading
        al[:] = alive
        death[:] = -1
        pv[:] = root_prev
        turn, node, path = 0, 0, [0]
        while True:
            if puct > 0:
                if prior[node, 0] < 0 or prior[node, 1] < 0 or prior[node, 2] < 0:
                    if fovea is None:
                        p = nb_net_policy(weights, nb_net_input(b, hd, hg, al, 0, crop))
                    else:
                        p = nb_fovea_prior(fovea, b, hd, hg, al, 0)
                    prior[node] = p
                    if rec:
                        ev.append(dict(e="prior", node=int(node), p=[float(x) for x in prior[node]],
                                       by="net1" if fovea is None else "mlp"))
                a = int(nb_select_puct(child, visits, value, prior, node, puct))
                if rec:
                    parent = int(visits[node])
                    fpu = value[node] / parent if parent > 0 else 0.5
                    cands = []
                    for m in range(3):
                        c = int(child[node, m])
                        q, cn = (fpu, 0) if c < 0 else (value[c] / visits[c], int(visits[c]))
                        u = puct * float(prior[node, m]) * math.sqrt(max(1, parent)) / (1 + cn)
                        cands.append(dict(a=m, child=c, n=cn, q=float(q), p=float(prior[node, m]), u=u, s=q + u,
                                          fpu=c < 0))
                    assert max(range(3), key=lambda m: (cands[m]["s"], -m)) == a
                    ev.append(dict(e="select", node=int(node), how="puct", parent=parent, fpu=float(fpu), c=puct,
                                   cands=cands, pick=a))
            else:
                a = int(nb_select(child, visits, value, node))
                if rec:
                    untried = [m for m in range(3) if child[node, m] < 0]
                    cands = []
                    if not untried:
                        ln = math.log(visits[node])
                        for m in range(3):
                            c = int(child[node, m])
                            q = value[c] / visits[c]
                            u = explore * math.sqrt(ln / visits[c])
                            cands.append(dict(a=m, child=c, n=int(visits[c]), q=float(q), u=u, s=q + u))
                    else:
                        cands = [dict(a=m, child=int(child[node, m]), n=int(visits[child[node, m]]) if child[node, m] >= 0
                                      else 0, untried=bool(child[node, m] < 0)) for m in range(3)]
                    ev.append(dict(e="select", node=int(node), how="ucb", parent=int(visits[node]), c=explore,
                                   cands=cands, pick=a, untried=untried))
            draws = []
            for i in range(R):                  # nb_simulated_opponents: nb_opponent_moves(_net), radius 0, no net
                moves[i] = 0
                if i == 0 or not al[i]:
                    continue
                free = free_moves(b, hd, hg, i)
                u = float(nb_uniform(rng))
                d = dict(i=i, free=free, u=u)
                if straight is None:                                    # nb_opponent_moves
                    if free:
                        moves[i] = free[int(u * len(free))]
                    d["how"] = "acaso"
                elif not free:
                    d["how"] = "preso"
                elif len(free) > 1 and free[0] == 0:
                    row = pv[i] + (2 * i if straight.shape[0] > 2 else 0)
                    bucket = int(nb_wall_bucket(b, hd[i, 0], hd[i, 1], hg[i]))
                    p = float(straight[row, len(free) - 2, bucket])
                    moves[i] = 0 if u < p else free[1 + int((u - p) / (1.0 - p) * (len(free) - 1))]
                    d.update(how="tabela", prev=int(pv[i]), bucket=bucket, p=p)
                    if base is not None:
                        d["p0"] = float(base[int(pv[i]), len(free) - 2, bucket])
                else:
                    moves[i] = free[int(u * len(free))]
                    d["how"] = "acaso"
                d["m"] = int(moves[i])
                draws.append(d)
            moves[0] = a
            turn = nb_step(b, hd, hg, al, death, turn, moves)
            for i in range(R):
                pv[i] = 0 if moves[i] == 0 else 1
            if rec:
                ev.append(dict(e="sim", draws=draws, a=a, heads=[[int(x) for x in hd[i]] for i in range(R)],
                               alive=[bool(x) for x in al], turn=int(turn)))
            nxt = int(child[node, a])
            leaf_node = nxt < 0
            if leaf_node and meta[NODES] < capacity:
                nxt = int(meta[NODES])
                meta[NODES] += 1
                child[node, a] = nxt
                if rec:
                    ev.append(dict(e="expand", node=int(node), a=a, new=nxt))
            if nxt >= 0:
                node = nxt
                path.append(node)
            if not al[0]:
                v = float(nb_death_value(al, death, alive, 0, turn, n0))
                if rec:
                    better = int(sum(1 for i in range(R) if alive[i] and al[i]))
                    tied = int(sum(1 for i in range(R) if alive[i] and not al[i] and death[i] == turn))
                    ev.append(dict(e="death", better=better, tied=tied, n0=n0, v=v))
                break
            if int(al.sum()) == 1:
                v = 1.0
                if rec:
                    ev.append(dict(e="last", v=v))
                break
            if leaf_node:
                v = float(nb_leaf_value(b, hd, al, alive, 0, n0))
                if rec:
                    counts, owner = territory_owner(b, hd, al)
                    assert [int(x) for x in counts] == [int(x) for x in nb_territory(b, hd, al)]
                    r0, c0 = int(hd[0, 0]), int(hd[0, 1])
                    ev.append(dict(e="leaf", counts=[int(counts[i]) if al[i] else None for i in range(R)], n0=n0,
                                   v=v, centre=[r0, c0], owner=crop_of(owner, r0, c0).tolist()))
                break
        if rec:
            ev.append(dict(e="backup", path=[int(x) for x in path], v=v,
                           before=[[int(visits[x]), float(value[x])] for x in path]))
        for x in path:
            visits[x] += 1
            value[x] += v
        meta[ITERATIONS] += 1
        if rec:
            out.append(ev)
    return out


def crop_of(a, r0, c0):
    n, h = a.shape[0], CROP // 2
    rows = (np.arange(r0 - h, r0 + h + 1)) % n
    cols = (np.arange(c0 - h, c0 + h + 1)) % n
    return a[np.ix_(rows, cols)]


def position(rec, t):
    """The game of a jogos record at turn t, as play() sees it at seat 0: (b, heads, heading, alive, seat of each
    index), with the opponent model's counts brought up to t on the way when `count` (play.opponents_model)."""
    from tron.encoding import MOVES, from_protocol
    from tron.engine import TronGame
    game = TronGame(n_riders=len(rec["starts"]), size=rec["n"], max_turns=10 ** 6, seed=rec["seed"])
    assert [[r.row, r.col] for r in game.riders] == [s[:2] for s in rec["starts"]]
    for k in range(t):
        game.step({r.index: MOVES[rec["moves"][k][r.index]] for r in game.alive})
    order = [0] + [r.index for r in game.alive if r.index != 0]
    return (*from_protocol(*game.observation(0)), order, game)


def counted(rec, t):
    """play.opponents_model called at every turn of seat 0 up to t, as play() does: (rider tables, prev, seen)."""
    from agents.mcts import play
    from tron.encoding import MOVES, from_protocol
    from tron.engine import TronGame
    play._seats.clear()
    play._field.clear()
    game = TronGame(n_riders=len(rec["starts"]), size=rec["n"], max_turns=10 ** 6, seed=rec["seed"])
    for k in range(t + 1):
        b, hs, hd, al = from_protocol(*game.observation(0))
        table, prev = play.opponents_model(b, hs, hd, play.straight(), play.count(), "MCTS_NET", None, True)
        if k < t:
            game.step({r.index: MOVES[rec["moves"][k][r.index]] for r in game.alive})
    seen = play._seats[(int(hs[0, 0]), int(hs[0, 1]))]["seen"]
    return table, prev, seen


def setup(kind, b, hs, hd, al, t, rec=None):
    """(search arguments, what the page shows about them) for one variant at this position."""
    from agents.mcts import fovea_root, play, sharp
    from agents.mcts.optimized import nb_net_input, nb_net_policy
    weights, crop, puct, _ = play.net("MCTS_NET")
    if kind == "ucb":
        return dict(weights=play._no_weights(), crop=1, puct=0.0), {}
    table, prev, seen = counted(rec, t) if rec is not None else (play.straight(), np.zeros(len(al), np.int32), None)
    args = dict(weights=weights, crop=crop, puct=puct, straight=np.ascontiguousarray(table), prev=prev,
                base=play.straight())
    shown = dict(prev=[int(x) for x in prev], count=play.count())
    if seen is not None:
        shown["seen"] = np.round(seen, 2).tolist()
    if kind == "redes":
        p_net = nb_net_policy(weights, nb_net_input(b, hs, hd, al, 0, crop))
        x = fovea_root.inputs(b, hs, hd, al, 0, nb_net_input(b, hs, hd, al, 0, fovea_root.CROP))
        seeds = sharp.seeds()
        each = np.array([fovea_root.policy(w, x) for w in seeds])
        mean = fovea_root.policy(seeds, x)
        k = sharp.k_at(t, sharp.K_OPEN, sharp.K_LATE)
        args["root"] = fovea_root.blend(p_net, mean, k)
        args["fovea"] = fovea_root.search_args(sharp.weights(), b, hs, hd, al, 0)
        r = lambda p: [round(float(v), 4) for v in p]
        shown.update(net=r(p_net), each=[r(p) for p in each], mean=r(mean), k=round(float(k), 4), blend=r(args["root"]))
    return args, shown


def run(kind, args, b, hs, hd, al, seed, warm, traced, capacity=1 << 14):
    from agents.mcts.optimized import new_tree
    tree = new_tree(capacity, seed)
    if "root" in args:
        tree[5][0] = args["root"]
    events = trace(tree, b, hs, hd, al, warm + traced, args["weights"], args["crop"], args["puct"],
                   args.get("straight"), args.get("prev"), args.get("fovea"), args.get("base"), record_from=warm)
    return tree, events


def snapshot(tree, before, events):
    """The nodes the page draws, as they were before the first iteration written down: the root, its children and the
    children of every node those iterations walk through. before: (child, visits, value, prior) copies."""
    child, visits, value, prior = before
    keep = {0}
    for ev in events:
        for e in ev:
            if e["e"] == "backup":
                keep.update(x for x in e["path"] if x < len(visits) and visits[x] > 0)
    nodes = {}
    for x in sorted(keep):
        if visits[x] == 0 and x != 0:
            continue
        for y in [x] + [int(c) for c in child[x] if c >= 0]:
            nodes[y] = dict(id=int(y), n=int(visits[y]), w=float(value[y]),
                            kids=[int(c) for c in child[y]],
                            p=[float(v) for v in prior[y]] if prior[y, 0] >= 0 else None)
    return list(nodes.values())


def make(kind, t, warm=WARM, traced=TRACED):
    from agents.mcts import play
    rec = json.loads(gzip.decompress((HERE / "jogos" / f"{GAME[kind]}.json.gz").read_bytes()))
    b, hs, hd, al, order, game = position(rec, t)
    args, shown = setup(kind, b, hs, hd, al, t, rec)
    seed = int(play._seed(hs, b))
    from agents.mcts.optimized import new_tree
    pre = new_tree(1 << 14, seed)
    if "root" in args:
        pre[5][0] = args["root"]
    trace(pre, b, hs, hd, al, warm, args["weights"], args["crop"], args["puct"], args.get("straight"),
          args.get("prev"), args.get("fovea"), args.get("base"))
    before = tuple(np.array(a, copy=True) for a in (pre[0], pre[1], pre[2], pre[5]))
    tree, events = run(kind, args, b, hs, hd, al, seed, warm, traced)
    r0, c0 = int(hs[0, 0]), int(hs[0, 1])
    final = [int(tree[1][tree[0][0, a]]) if tree[0][0, a] >= 0 else 0 for a in range(3)]
    return dict(kind=kind, game=GAME[kind], turn=t, warm=warm, seats=order, heads=hs.tolist(), heading=hd.tolist(),
                centre=[r0, c0], crop=CROP, board=crop_of(b, r0, c0).tolist(), n0=int(al.sum()),
                nodes=snapshot(tree, before, events), iterations=events, shown=shown, root_after=final,
                played=int(rec["moves"][t][0]))


def pick_turn(kind, lo=60, hi=400, near=6):
    """The first turn in [lo, hi) with an opponent's head within `near` cells of ours (torus, either axis), at least 6
    riders alive and our rider not sealed off: a position where the opponents' draws matter."""
    from tron.optimized.fill import nb_isolated
    rec = json.loads(gzip.decompress((HERE / "jogos" / f"{GAME[kind]}.json.gz").read_bytes()))
    hi = min(hi, len(rec["moves"]) - 1)
    b, hs, hd, al, order, game = position(rec, lo)
    from tron.encoding import MOVES, from_protocol
    for t in range(lo, hi):
        b, hs, hd, al = from_protocol(*game.observation(0))
        n = b.shape[0]
        d = np.abs(hs[1:] - hs[0])
        d = np.minimum(d, n - d).max(1)
        if len(al) >= 6 and d.min() <= near and not nb_isolated(b, hs, al, 0):
            return t
        game.step({r.index: MOVES[rec["moves"][t][r.index]] for r in game.alive})
    raise ValueError(f"{kind}: no turn in [{lo}, {hi}) with an opponent within {near}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn", nargs=3, type=int, default=None, help="the turns for ucb, tabela, redes")
    ap.add_argument("--out", default=str(HERE / "arvores.json.gz"))
    a = ap.parse_args()
    out = {}
    for j, kind in enumerate(GAME):
        t = a.turn[j] if a.turn else pick_turn(kind)
        out[kind] = make(kind, t)
        ev = out[kind]["iterations"]
        print(kind, "turn", t, "paths", [len(next(e for e in it if e["e"] == "backup")["path"]) for it in ev],
              "ends", [it[-2]["e"] for it in ev], "root after", out[kind]["root_after"])
    Path(a.out).write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9))
    print(a.out)


if __name__ == "__main__":
    main()
