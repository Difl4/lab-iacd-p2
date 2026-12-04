"""How many steps a real opponent gains on the search's table opponent (24 Nov, Tiago: the margin should be measured,
not chosen). From a staff-game position, the board d turns later is built twice: everyone's real moves, and our
real moves with every opponent drawn from the search's table (agents.mcts.optimized.nb_opponent_moves_net, as the
search draws them, pooled table, no in-game counting). Each board's cells are histogrammed by gap = (nearest
opponent's distance) - (our distance), so our territory at any margin m is the count of cells with gap > m.

MARGIN_OURS=prior draws our moves on the table's boards too, from the net the search's nodes take their priors from
(sharp.weights, optimized.nb_fovea_prior, rooted at the position): our play deep in a search, where nodes have few
visits, is that net's rather than a full search's (24 Nov, Tiago: the deeper the level the less accurate).
MARGIN_OURS=search plays us as the search itself does: sharp.play searches the position (its tree's node is our own
moves only, the opponents drawn afresh at every visit), and each line takes our move at a node in proportion to its
children's visits, ending where the tree ends, as the search's lines end at their leaf; a depth's board is then
averaged over the lines that reach it (`reach`: their share). MARGIN_EVERY (default 10) turns between positions.
MARGIN_SEAT=margin searches with agents.mcts.margin.play instead (the margin table in place, its phase the real
turn): what is left over for table.py --base.
MARGIN_OPP=model.json draws the opponents from the cheap move model of ../2026-11-24-opponent-direction
(features.cheap_moves: its weights `w`) instead of the table, each rider's straight run and last turn's side taken
from the real game at the position.

Run: python measure.py TRANSCRIPTS.zip OUT.npz [samples shard shards]"""
import os
import re
import sys
import zipfile

import numpy as np
from numba import njit

from agents.mcts import play as P
from agents.mcts.optimized import nb_opponent_moves_net
from agents.mcts.standard import read_table
from data.import_games import parse_transcript
from tron.encoding import DC, DR
from tron.optimized.rules import nb_step

US = "the-gummy-bears"
D = int(__import__("os").environ.get("MARGIN_D", "10"))  # turns ahead
K = 24          # gaps clipped to [-K, K]; a cell no opponent reaches counts as K
EVERY = int(os.environ.get("MARGIN_EVERY", "10"))
OURS = os.environ.get("MARGIN_OURS", "real")
OPP = os.environ.get("MARGIN_OPP", "")


@njit
def bfs(board, heads, alive, sources):
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    qr = np.empty(n * n, np.int32)
    qc = np.empty(n * n, np.int32)
    tail = 0
    for i in range(alive.shape[0]):
        if alive[i] and sources[i] and dist[heads[i, 0], heads[i, 1]] < 0:
            dist[heads[i, 0], heads[i, 1]] = 0
            qr[tail] = heads[i, 0]
            qc[tail] = heads[i, 1]
            tail += 1
    h = 0
    while h < tail:
        r, c = qr[h], qc[h]
        h += 1
        for k in range(4):
            rr, cc = (r + DR[k]) % n, (c + DC[k]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                qr[tail] = rr
                qc[tail] = cc
                tail += 1
    return dist


@njit
def gap_hist(board, heads, alive, me, out):
    n = board.shape[0]
    mine = np.zeros(alive.shape[0], np.bool_)
    mine[me] = True
    du = bfs(board, heads, alive, mine)
    do = bfs(board, heads, alive, ~mine)
    for r in range(n):
        for c in range(n):
            if du[r, c] > 0:
                g = K if do[r, c] < 0 else min(K, max(-K, do[r, c] - du[r, c]))
                out[g + K] += 1


def features(board, heads, alive, me, n):
    d = [min(abs(heads[i, 0] - heads[me, 0]), n - abs(heads[i, 0] - heads[me, 0])) +
         min(abs(heads[i, 1] - heads[me, 1]), n - abs(heads[i, 1] - heads[me, 1])) for i in range(len(alive))
         if alive[i] and i != me]
    return min(d), sum(x <= 20 for x in d), int(alive.sum()), float((board == 0).mean())


def main(zpath, out, samples=32, shard=0, shards=1):
    table = read_table(P.Path(P.__file__).parent / "weights" / "straight_staff_open.json")
    z = zipfile.ZipFile(zpath)
    W = P._no_weights()
    if OPP:
        import json
        sys.path.insert(0, str(P.Path(__file__).resolve().parents[1] / "2026-11-24-opponent-direction"))
        from features import cheap_moves
        OW = np.array(json.loads(open(OPP).read())["w"], np.float64)
    if OURS == "prior":
        from agents.mcts import fovea_root, sharp
        from agents.mcts.optimized import nb_fovea_prior
        FW = sharp.weights()
    if OURS == "search":
        from agents.mcts import sharp
        from tron.encoding import DIRECTIONS
        seat = sharp.play
        if os.environ.get("MARGIN_SEAT") == "margin":
            from agents.mcts import margin
            seat = margin.play
    rows, real_h, sim_h, simdead, reach_h = [], [], [], [], []
    names = sorted(x for x in z.namelist() if re.match(r"\d{4}-\d\d-\d\d/\d+\.txt$", x))
    for name in names[shard::shards]:
        text = z.read(name).decode()
        if US not in text[:3000]:
            continue
        g = parse_transcript(text)
        T, n = g["teams"], g["size"]
        k = len(T)
        me = T.index(US)
        mv = g["moves"].astype(np.int32)
        board = np.zeros((n, n), np.uint8)
        heads = g["starts"][:, :2].astype(np.int32).copy()
        heading = g["starts"][:, 2].astype(np.int32).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(k, np.bool_)
        death = np.full(k, -1, np.int32)
        states = [(board.copy(), heads.copy(), heading.copy(), alive.copy())]
        runs, sides = [np.zeros(k, np.int32)], [np.zeros(k, np.int32)]
        for t in range(len(mv)):
            sides.append(np.where(mv[t] != 0, mv[t], sides[-1]).astype(np.int32))
            runs.append(np.where(mv[t] == 0, runs[-1] + 1, 0).astype(np.int32))
            nb_step(board, heads, heading, alive, death, t, mv[t])
            states.append((board.copy(), heads.copy(), heading.copy(), alive.copy()))
            if not alive[me] or alive.sum() <= 1:
                break
        for t0 in range(EVERY * 2, len(states) - D, EVERY):
            if not states[t0 + D][3][me] or states[t0 + D][3].sum() < 2:
                continue
            b0, h0, g0, a0 = states[t0]
            prev = (mv[t0 - 1] != 0).astype(np.int32)
            rh = np.zeros((D + 1, 2 * K + 1), np.int64)
            for d in range(D + 1):
                b, h, _, a = states[t0 + d]
                gap_hist(b, h, a, me, rh[d])
            sh = np.zeros((D + 1, 2 * K + 1), np.float64)
            dead = np.zeros(D + 1)
            rng = np.array([hash((name, t0)) & 0xFFFFFFFFFFFF], np.uint64)
            om = np.zeros(k, np.int64)
            if OURS == "prior":
                fargs = fovea_root.search_args(FW, b0, h0, g0.astype(np.int8), a0, me)
                draw = np.random.default_rng(int(rng[0]) & 0xFFFFFFFF)
            if OURS == "search":
                pos = lambda i: (int(h0[i, 0]), int(h0[i, 1]), DIRECTIONS[int(g0[i])])
                P._reuse["tree"] = None
                if P._forest["trees"] is not None:
                    P._forest["trees"][1][:] = 0             # so a move answered without a search shows as one
                sharp._clock.update(filled=int(np.count_nonzero(b0)) - 1, turn=t0 - 1)   # its next call: turn t0
                seat(b0.astype(np.int64), pos(me), [pos(i) for i in range(k) if a0[i] and i != me])
                child, visits = P._forest["trees"][0][0].copy(), P._forest["trees"][1][0].copy()
                if visits[0] == 0:
                    continue                                 # sealed off or alone: play() fills, no tree
                draw = np.random.default_rng(int(rng[0]) & 0xFFFFFFFF)
            reached = np.zeros(D + 1)
            for s in range(samples):
                b, h, hg, a = b0.copy(), h0.copy(), g0.copy(), a0.copy()
                de = np.full(k, -1, np.int32)
                pv = prev.copy()
                ls, rn = sides[t0].copy(), runs[t0].copy()
                acc = np.zeros(2 * K + 1, np.int64)
                gap_hist(b, h, a, me, acc)
                sh[0] += acc
                reached[0] += 1
                node = 0
                for d in range(1, D + 1):
                    if OURS == "search" and a[me]:
                        if node < 0:
                            break
                        cv = np.array([visits[c] if c > 0 else 0 for c in child[node]], np.float64)
                        if cv.sum() == 0:
                            break                    # the tree ends here: this line's leaf
                        ours = int(draw.choice(3, p=cv / cv.sum()))
                        node = int(child[node, ours])
                    reached[d] += 1
                    if a[me]:
                        if OPP:
                            cheap_moves(b, h, hg, a, me, rng, om, OW, pv, ls, rn)
                        else:
                            nb_opponent_moves_net(b, h, hg, a, me, rng, om, W, 1, -1, np.zeros(k, np.bool_), table, pv)
                        step = om.astype(np.int32)
                        step[me] = mv[t0 + d - 1][me]
                        if OURS == "prior":
                            pr = np.asarray(nb_fovea_prior(fargs, b, h, hg.astype(np.int8), a, me), np.float64)
                            for m in range(3):
                                hh = (hg[me] + (0, -1, 1)[m]) % 4
                                if b[(h[me, 0] + DR[hh]) % n, (h[me, 1] + DC[hh]) % n]:
                                    pr[m] = 0.0
                            if pr.sum() > 0:
                                step[me] = draw.choice(3, p=pr / pr.sum())
                        if OURS == "search":
                            step[me] = ours
                        pv = (step != 0).astype(np.int32)
                        ls = np.where(step != 0, step, ls).astype(np.int32)
                        rn = np.where(step == 0, rn + 1, 0).astype(np.int32)
                        nb_step(b, h, hg, a, de, t0 + d - 1, step)
                    if a[me]:
                        acc[:] = 0
                        gap_hist(b, h, a, me, acc)
                        sh[d] += acc
                    else:
                        dead[d] += 1
            real_h.append(rh)
            with np.errstate(invalid="ignore", divide="ignore"):
                sim_h.append(sh / reached[:, None])          # NaN where no line reaches
                simdead.append(dead / reached)
            reach_h.append(reached / samples)
            rows.append((name, t0, T[int(np.argmin([1e9 if (i == me or not a0[i]) else
                                                     min(abs(h0[i, 0] - h0[me, 0]), n - abs(h0[i, 0] - h0[me, 0])) +
                                                     min(abs(h0[i, 1] - h0[me, 1]), n - abs(h0[i, 1] - h0[me, 1]))
                                                     for i in range(k)]))], *features(b0, h0, a0, me, n)))
        print(name, len(rows), flush=True)
    np.savez(out, real=np.array(real_h), sim=np.array(sim_h), simdead=np.array(simdead), reach=np.array(reach_h),
             game=np.array([r[0] for r in rows]), turn=np.array([r[1] for r in rows]),
             nearest_team=np.array([r[2] for r in rows]), near=np.array([r[3] for r in rows]),
             within20=np.array([r[4] for r in rows]), alive=np.array([r[5] for r in rows]),
             free=np.array([r[6] for r in rows]), K=K, D=D)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:]))
