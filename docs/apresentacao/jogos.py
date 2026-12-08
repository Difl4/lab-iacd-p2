"""The presentation's own games: one per section that explains an agent, with that agent playing in seat 0 at its real
clock and what it computes recorded at the moment it decides (not recomputed afterwards).

    uv run python docs/apresentacao/jogos.py iterative --seed 2    # -> docs/apresentacao/jogos/iterative.json.gz

Agents (seat 0):
  voronoi    agents.voronoi_greedy; the page computes its scores from the board, so only the moves are kept
  iterative  agents.mm_iterative at its 0.75 s (minimax against the nearest opponent, alpha-beta, iterative deepening):
             the cells our rider and that opponent entered in every position the search made (its own `result`,
             wrapped to count), the depth it finished and the positions it evaluated
  brs        agents.mm_brs_fast at its 0.75 s: the depth it finished, its principal line (ours, and the reply of the
             opponent that hurts us most) read from the moves the search remembers (_best, _child), and the cells the
             riders entered in every position of the depths it finished. Its search is compiled, so those counts come
             from a copy of _max_node with counters, run again over the same depths in the same order; the copy must
             pick the agent's move (`agree` counts it)
  mcts       the MCTS of the opponent-model sessions (experiments/2026-11-12-opponent-model/search_record.py: net1, the
             P(straight) table with counting, one tree, 800 iterations): where our simulated rider and the simulated
             opponents went, and the root's visits; sealed off, the endgame fill as the agent plays it
  acaso      the same MCTS without the opponent model: net1 for our moves, every simulated opponent choosing at random
             among its free moves (search_record's settings under an entry of its own, MCTS_NET_F: no table, opponent
             radius 0)
  redes      the MCTS of `mcts` whose fresh root starts from the submitted agent's priors (agents.mcts.sharp): net1's
             blended with the mean of the twenty MLPs at that turn's k; below the root, net1's priors (the submitted
             agent puts the MLP there too, on one tree shared by its cores). Also what the networks read and their
             probabilities, as build.py records them for the official games

The other 15 seats are teammates' agents at the clocks of the field calibrated on 1 Dec to stand in for the tournament's
teams (each seat's clock is set for its own call only, since modules share clocks); the top team's MCTS stand-in is
replaced by mm_brs_fair, so that no seat but the explained one searches with the nets. A game ends when seat 0 dies.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "experiments" / "2026-11-08-board-variants"),
                str(ROOT / "experiments" / "2026-11-12-opponent-model")]

from agents.mm_brs_fast.search import _child_of, _evaluate, _ordered, _safe_move  # noqa: E402
from tron.optimized._jit import njit  # noqa: E402
from tron.optimized.rules import nb_step_undoable, nb_undo_step  # noqa: E402

FIELD = [("mm_brs_fair", None), ("mm_brs_table", 0.7), ("voronoi_greedy", None), ("mm_table", 1.0),
         ("voronoi_greedy", None), ("mm_maxn", 0.5), ("greedy_space", None), ("mm_paranoid_all", 0.3),
         ("mm_brs_fast", 0.05), ("mm_alphabeta", None), ("greedy_space", None), ("greedy_space", None),
         ("mm_iterative", 0.6), ("minimax", None), ("safe_random", None)]
LABEL = {"voronoi": "voronoi_greedy", "iterative": "mm_iterative", "brs": "mm_brs_fast", "mcts": "MCTS (net1 + tabela)", "acaso": "MCTS (adversários ao acaso)", "redes": "MCTS (redes na raiz)"}
ENTRY = {"mcts": "MCTS_NET_D", "acaso": "MCTS_NET_F", "redes": "MCTS_NET_D"}


def field():
    """The 15 field seats' play() functions and labels."""
    import importlib

    import agents.mm_delay_loss.search as delay
    import agents.mm_iterative.search as iterative
    import agents.mm_paranoid.search as paranoid
    import agents.mm_paranoid_all.search as base
    import agents.mm_table.clock as clock
    clocked = (base, paranoid, iterative, delay)

    def clocked_play(fn, seconds):
        def play(board, position, opponent_heads):
            saved = [m.TIME_LIMIT for m in clocked], clock.LIMIT_S
            for m in clocked:
                m.TIME_LIMIT = seconds
            clock.LIMIT_S = seconds + clock.RESERVE_S
            try:
                return fn(board, position, opponent_heads)
            finally:
                for m, v in zip(clocked, saved[0]):
                    m.TIME_LIMIT = v
                clock.LIMIT_S = saved[1]
        return play

    seats, labels = [], []
    for agent, seconds in FIELD:
        fn = importlib.import_module(f"agents.{agent}.play").play
        seats.append(fn if seconds is None else clocked_play(fn, seconds))
        labels.append(agent if seconds is None else f"{agent} {str(seconds).replace('.', ',')} s")
    return seats, labels


def levels(total, floor=0.002):
    """[cell, level 1..8] of the cells counted at least `floor` of the top count (log scale against the top)."""
    top = int(total.max()) if total.size else 0
    if top == 0:
        return []
    keep = np.flatnonzero(total >= max(1, floor * top))
    lv = np.clip(np.ceil(np.log1p(total[keep]) / np.log1p(top) * 8), 1, 8).astype(int)
    return [(int(c), int(x)) for c, x in zip(keep, lv)]


@njit
def _counted(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo,
             own, opp):
    """agents/mm_brs_fast/search.py's _max_node line for line, without the clock, counting the cells the riders
    enter in every position it makes (own: us, opp: the opponents)."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        return _evaluate(board, all_heads, all_alive, R, depth, ctl, np.inf)
    n = board.shape[0]
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = moves[depth]
    rec = undo[depth]
    guess = best[node] if node >= 0 else -1
    value, best_move = -np.inf, -1
    for t in range(3):
        my_move = _ordered(t, guess, 3)
        o = _child_of(node, my_move, child, ctl)
        mv[0] = my_move
        living = 0
        for i in range(1, R):
            mv[i] = 0
            if alive[i]:
                mv[i] = _safe_move(board, heads, heading, i)
                living += 1
        count = 3 * living
        opp_guess = best[o] if o >= 0 else -1
        v, best_branch = np.inf, -1
        b = beta
        for s in range(count):
            branch = _ordered(s, opp_guess, count)
            k, who = branch // 3, 0
            for i in range(1, R):
                if alive[i]:
                    if k == 0:
                        who = i
                        break
                    k -= 1
            keep = mv[who]
            mv[who] = branch % 3
            nxt = _child_of(o, branch, child, ctl) if depth > 1 else -1
            nb_step_undoable(board, heads, heading, alive, mv, rec)
            if alive[0]:
                own[heads[0, 0] * n + heads[0, 1]] += 1
            for i in range(1, R):
                if alive[i]:
                    opp[heads[i, 0] * n + heads[i, 1]] += 1
            w = _counted(board, all_heads, heading, all_alive, R, depth - 1, alpha, b, nxt, child, best, ctl,
                         moves, undo, own, opp)
            nb_undo_step(board, heads, heading, alive, rec)
            mv[who] = keep
            if w < v:
                v, best_branch = w, branch
            if v <= alpha:
                break
            b = min(b, v)
        if o >= 0:
            best[o] = best_branch
        if v > value:
            value, best_move = v, my_move
        if value >= beta:
            break
        alpha = max(alpha, value)
    if node >= 0:
        best[node] = best_move
    return value


class Focus:
    """Seat 0: decide(b, hs, hd, al) -> (move, row, maps) on play()'s arrays (us first, the living opponents after,
    in seat order); `order` maps those indices back to seats."""

    def __init__(self, kind):
        self.kind = kind
        if kind in ENTRY:
            import os

            import search_record as SR
            os.environ.update({"MCTS_NET_F": os.environ["MCTS_NET_B"], "MCTS_OPPONENTS_F": "0"})

            from agents.mcts import play
            assert play.straight(ENTRY[kind]) is None or kind != "acaso", "the random-opponent entry found a table"
            self.SR, self.play = SR, play
            play._seats.clear()
            play._field.clear()
            self.forest = play.new_forest(1, play.CAPACITY, 0)
            self.counts = None
        self.active, self.depth, self.agree, self.decisions = False, 0, 0, 0
        if kind in ("brs", "iterative"):
            mod = __import__(f"agents.{'mm_brs_fast' if kind == 'brs' else 'mm_iterative'}.search", fromlist=["x"])
            self.mod, inner = mod, mod.search

            def search(state, depth):            # the agent's own search; the depth it finished, noted (seat 0 only)
                out = inner(state, depth)
                if self.active:
                    self.depth = depth
                return out
            mod.search = search
        if kind == "iterative":
            inner_result, self.positions = self.mod.result, 0

            def result(state, my_move, opp_move):    # every position the search makes, its riders' cells counted
                out = inner_result(state, my_move, opp_move)
                if self.active:
                    n = out[0].shape[0]
                    self.positions += 1
                    for i, counts in ((0, self.own), (1, self.opp)):
                        if out[3][i]:
                            counts[out[1][i, 0] * n + out[1][i, 1]] += 1
                return out
            self.mod.result = result
        if kind == "voronoi":
            from agents.voronoi_greedy.play import play as fn
            self.fn = fn

    def decide(self, obs, b, hs, hd, al, order, t):
        n = b.shape[0]
        row, maps = {}, {}
        if self.kind == "voronoi":
            from tron.encoding import MOVES
            return MOVES.index(self.fn(*obs)), row, maps
        if self.kind == "iterative":
            M = self.mod
            self.own, self.opp = np.zeros(n * n, np.int64), np.zeros(n * n, np.int64)
            self.depth, self.positions, self.active = 0, 0, True
            try:
                move = int(M.policy(b, hs, hd, al, 0, 0.0))
            finally:
                self.active = False
            opp = M.nearest_opponent(hs, al, 0, n)
            if opp is not None:
                maps["own"], maps["opp"] = levels(self.own), levels(self.opp)
                row.update(depth=self.depth, positions=self.positions, versus=int(order[opp]))
            return move, row, maps
        if self.kind == "brs":
            from agents.mm_paranoid.search import nearest_opponents
            from tron.optimized.fill import nb_isolated
            B = self.mod
            self.depth, self.active = 0, True
            try:
                move = int(B.policy(b, hs, hd, al, 0, 0.0))
            finally:
                self.active = False
            if nb_isolated(b, hs, al, 0) or self.depth == 0:
                return move, row, maps
            line = self.principal_line(b, hs, hd, al, order)
            team = nearest_opponents(hs, al, 0, n, len(al))
            riders = [0, *team]
            others = [i for i in range(len(al)) if al[i] and i not in riders]
            R = len(riders)
            all_heads = np.concatenate((hs[riders], hs[others])).astype(np.int32)
            all_alive = np.ones(len(all_heads), np.bool_)
            heading = hd[riders].astype(np.int8)
            own, opp = np.zeros(n * n, np.int64), np.zeros(n * n, np.int64)
            child = np.full(B._child.shape, -1, np.int32)
            best = np.full(B._best.shape, -1, np.int16)
            ctl = np.array([0, 1], np.int64)
            from tron.standard.rules import UNDO_COLUMNS
            again = -1
            for depth in range(1, self.depth + 1):
                moves = np.zeros((depth + 1, R), np.int64)
                undo = np.empty((depth + 1, R, UNDO_COLUMNS), np.int32)
                _counted(b.copy(), all_heads.copy(), heading.copy(), all_alive.copy(), R, depth, -np.inf, np.inf, 0,
                         child, best, ctl, moves, undo, own, opp)
                again = int(best[0]) if best[0] >= 0 else 0
            self.decisions += 1
            self.agree += again == move
            maps["own"], maps["opp"] = levels(own), levels(opp)
            row.update(depth=self.depth, positions=int(own.sum() + 0), same=bool(again == move))
            if line:
                us, them, who = line
                maps["pvus"] = [(c, 1 + min(7, i)) for i, c in enumerate(us)]
                maps["pvthem"] = [(c, 1 + min(7, i)) for i, c in enumerate(them)]
                row.update(brs_who=who)
            return move, row, maps
        play, SR = self.play, self.SR
        end = int(play.endgame_move(b, hs, hd, al, 0)) if play.endgame_on() else -1
        if end >= 0:
            return end, row, maps
        if self.counts is None or self.counts.shape[1] != n * n:
            self.counts = np.zeros((len(al), n * n), np.int32)
        if self.kind == "redes":
            move, root = self.with_nets(b, hs, hd, al, t, row, maps)
        else:
            move, root = SR.one_search(ENTRY[self.kind], b, hs, hd, al, self.forest, self.counts)
        maps["own"] = [tuple(x) for x in SR.levels(self.counts[0])]
        maps["opp"] = [tuple(x) for x in SR.levels(self.counts[1:len(hs)].sum(0))]
        row.update(visits=root)
        return int(move), row, maps

    def with_nets(self, b, hs, hd, al, t, row, maps):
        """SR.one_search with the fresh root's priors set as agents.mcts.play._play sets them for root_prior, plus
        what the networks read (build.py's layers) and their probabilities."""
        from leafbench import voronoi
        from mapview import levels_of

        from agents.mcts import fovea_root, sharp
        from agents.mcts.optimized import nb_net_input, nb_net_policy
        play, SR, entry = self.play, self.SR, ENTRY[self.kind]
        n = b.shape[0]
        weights, crop, puct, radius = play.net(entry)
        place, f, s = fovea_root.frame_of(int(hs[0, 0]), int(hs[0, 1]), int(hd[0]))
        xm = fovea_root.inputs(b, hs, hd, al, 0, nb_net_input(b, hs, hd, al, 0, fovea_root.CROP))
        p_net = nb_net_policy(weights, nb_net_input(b, hs, hd, al, 0, crop))
        seeds = sharp.seeds()
        each = np.array([fovea_root.policy(w, xm) for w in seeds])
        mean = fovea_root.policy(seeds, xm)
        k = sharp.k_at(t, sharp.K_OPEN, sharp.K_LATE)
        prior = fovea_root.blend(p_net, mean, k)
        how, prev = play.straight(entry), None
        if how is not None:
            how, prev = play.opponents_model(b, hs, hd, how, play.count(entry), entry, play.carry(entry),
                                             play.prev_known(entry))
        play.clear_forest(self.forest, play._seed(hs, b))
        tree = tuple(a[0] for a in self.forest)
        tree[5][0, :] = prior                                  # the fresh root: _play's root_prior
        self.counts[:len(hs)] = 0
        SR.search_recorded(tree, b, hs, hd, al, 0, SR.ITERATIONS, weights, crop, puct, radius, how, prev,
                           self.counts[:len(hs)])
        child, visits = tree[0], tree[1]
        root = [int(visits[child[0, a]]) if child[0, a] >= 0 else 0 for a in range(3)]
        coarse, _ = fovea_root.exterior_and_heads(b, hs, hd, al, 0)
        block = fovea_root.BAND_IDX[place]
        ext = np.where(block >= 0, coarse[np.maximum(block, 0)], 0.0)
        win = ((np.abs(f) <= fovea_root.CROP // 2) & (np.abs(s) <= fovea_root.CROP // 2)).astype(float)
        hc = hs[1:, 0] * n + hs[1:, 1]
        near = np.zeros(n * n)
        near[hc[np.argsort(np.abs(f[hc]) + np.abs(s[hc]), kind="stable")[:fovea_root.K]]] = 1
        terr = voronoi(b, hs, al)[0] == 0
        maps.update(win=levels_of(win, top=1), ext=levels_of(ext, top=1, floor=0.02), heads=levels_of(near, top=1),
                    terr=levels_of(terr.astype(float), top=1))
        r3 = lambda p: [round(float(v), 3) for v in p]
        row.update(net=r3(p_net), mean=r3(mean), lo=r3(each.min(0)), hi=r3(each.max(0)), k=round(float(k), 3),
                   prior=r3(prior))
        return int(play.best_move(self.forest)), root

    def principal_line(self, b, hs, hd, al, order):
        """The line mm_brs_fast's search remembers: our move, then the reply of the opponent that hurts us most, and
        on; the riders the search left out stand still as trail. (our cells, their cells, the seats that replied)"""
        from agents.mm_paranoid.search import nearest_opponents
        from tron.optimized.fill import nb_isolated
        from tron.standard.rules import step
        B, n = self.mod, b.shape[0]
        if nb_isolated(b, hs, al, 0):
            return None
        team = nearest_opponents(hs, al, 0, n, len(al))
        if not team:
            return None
        riders = [0, *team]
        bb, h, d, a = b.copy(), hs[riders].astype(np.int32), hd[riders].astype(np.int8), np.ones(len(riders), np.bool_)
        us, them, who_all, node = [], [], [], 0
        for _ in range(max(self.depth, 1)):
            ours = int(B._best[node]) if node >= 0 else -1
            if ours < 0:
                break
            opp = int(B._child[node, ours])
            branch = int(B._best[opp]) if opp >= 0 else -1
            mv = np.zeros(len(riders), np.int32)
            mv[0] = ours
            for i in range(1, len(riders)):
                if a[i]:
                    mv[i] = B._safe_move(bb, h, d, i)
            who = -1
            if branch >= 0:
                k = branch // 3
                for i in range(1, len(riders)):
                    if a[i]:
                        if k == 0:
                            who = i
                            break
                        k -= 1
                mv[who] = branch % 3
            step(bb, h, d, a, np.full(len(riders), -1, np.int32), 0, mv)
            if a[0]:
                us.append(int(h[0, 0]) * n + int(h[0, 1]))
            if who > 0 and a[who]:
                them.append(int(h[who, 0]) * n + int(h[who, 1]))
                who_all.append(int(order[riders[who]]))
            if branch < 0 or not a[0]:
                break
            node = int(B._child[opp, branch])
        return us, them, sorted(set(who_all))


def play_one(kind, seed, max_turns=2000):
    from leafbench import voronoi

    from tron.encoding import MOVES, from_protocol, heading_index
    from tron.engine import TronGame
    from tron.optimized.fill import nb_isolated
    seats, labels = field()
    focus = Focus(kind)
    R = 1 + len(seats)
    game = TronGame(n_riders=R, size=128, max_turns=max_turns, seed=seed)
    starts = [[r.row, r.col, heading_index(r.direction)] for r in game.riders]
    moves, rows, turns, seconds, sealed_at = [], [], {}, [], None
    while not game.over and game.riders[0].alive:
        t = game.turn
        alive_now = [r.index for r in game.alive]
        order = [0] + [i for i in alive_now if i != 0]
        obs = game.observation(0)
        b, hs, hd, al = from_protocol(*obs)
        start = time.perf_counter()
        move, row, maps = focus.decide(obs, b, hs, hd, al, order, t)
        seconds.append(time.perf_counter() - start)
        sealed = bool(nb_isolated(b, hs, al, 0))
        if sealed and sealed_at is None:
            sealed_at = t
        terr = voronoi(b, hs, al)[0] == 0
        row.update(played=int(move), alive=len(alive_now), terr=int(terr.sum()), sealed=sealed)
        rows.append(row)
        if maps:
            turns[t] = maps
        chosen = {0: MOVES[move]}
        for i in alive_now[1:]:
            try:
                chosen[i] = seats[i - 1](*game.observation(i))
            except Exception:   # an agent's failure is an incident, as in the tournament: it goes forward
                chosen[i] = "forward"
        moves.append([MOVES.index(chosen[i]) if chosen.get(i) in MOVES else 0 for i in range(R)])
        game.step(chosen)
        if game.turn % 50 == 0:
            print(f"  {kind} turn {game.turn}: {len(game.alive)} alive, seat 0 {np.mean(seconds):.3f} s/move",
                  flush=True)
    deaths = [r.death_turn for r in game.riders]
    me = game.riders[0]
    if me.alive:
        place = (1 + len(game.alive)) / 2
    else:
        later = sum(1 for r in game.riders if r.alive or r.death_turn > me.death_turn)
        same = sum(1 for r in game.riders if not r.alive and r.death_turn == me.death_turn)
        place = later + (same + 1) / 2
    return dict(kind=kind, seed=seed, label=LABEL[kind], teams=[LABEL[kind]] + labels, n=128, starts=starts,
                moves=moves, deaths=deaths, place=place, sealed_at=sealed_at, rows=rows,
                turns={str(t): m for t, m in turns.items()},
                seconds=dict(mean=float(np.mean(seconds)), max=float(np.max(seconds)), moves=len(seconds)),
                agree=[focus.agree, focus.decisions])


def check_replay(rec):
    """The recorded moves, replayed by the optimized rules, kill each rider on the turn the game did."""
    from mapview import _replay
    steps = _replay(dict(n=rec["n"], starts=rec["starts"], moves=rec["moves"]))
    died = {}
    for t, s in enumerate(steps):
        for i in s["died"]:
            died[i] = t + 1
    bad = [i for i, d in enumerate(rec["deaths"]) if d is not None and died.get(i) != d]
    assert not bad, f"replay disagrees on the deaths of seats {bad}"
    return len(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=sorted(LABEL))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--turns", type=int, default=2000, help="a cap on the game's turns (a smoke test: a few)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = play_one(a.kind, a.seed, a.turns)
    steps = check_replay(rec)
    out = Path(a.out or HERE / "jogos" / f"{a.kind}.json.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 9))
    print(f"{out}: {len(rec['moves'])} turns ({steps} replayed), place {rec['place']}, sealed at {rec['sealed_at']},"
          f" seat 0 {rec['seconds']['mean']:.3f} s/move (max {rec['seconds']['max']:.3f}),"
          f" recorded copy agrees {rec['agree'][0]}/{rec['agree'][1]}")


if __name__ == "__main__":
    main()
