"""Which model of the other riders' moves predicts them? Scored on the staff's games, held-out days.

    python predict.py [--train weekly/2026-11-09 weekly/2026-11-10 weekly/2026-11-11] [--test weekly/2026-11-12]

A decision: a rider alive with at least two free moves. Features: its previous move (straight / turned), the number
of free moves, how far it can go straight before a wall (1, 2, 3-4, 5-8, 9+ cells), its team. Every model gives a
probability to the forward move and splits the rest evenly over the legal turns (a model of turning direction is a
separate question), so the models differ only in P(straight):
  uniform            1 / legal moves
  flat               one rate, the field's
  markov             one rate per previous move (the field's)
  markov+team online markov as the prior, moved by the rider's own decisions seen so far in the game (per team,
                     per previous move; the realistic deployment: identify each opponent while playing it)
  markov+features    a rate per (previous move, free moves, wall ahead), falling back to markov where unseen
  net1               our policy net's move probabilities for that rider, restricted to its legal moves
Score: mean log-likelihood of the actual move (nats, higher is better) and top-1 accuracy, on the test days'
decisions, all and three-free only, and per team. Stored games replayed (tron.archive)."""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from tron import archive  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

WALL = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 10 ** 9))     # 0: forward blocked (p unused)


def wall_bucket(d):
    return next(i for i, (lo, hi) in enumerate(WALL) if lo <= d <= hi)


def distribution(p, legal):
    """P over the three moves: p on forward when legal, the rest evenly over the legal turns."""
    out = np.zeros(3)
    turns = [m for m in (1, 2) if legal[m]]
    if legal[0]:
        out[0] = p if turns else 1.0
        for m in turns:
            out[m] = (1 - p) / len(turns)
    else:
        for m in turns:
            out[m] = 1 / len(turns)
    return out


class Uniform:
    def fit(self, rows):
        return self

    def p(self, d):
        return 1 / d["nfree"]

    def observe(self, d):
        pass


class Flat(Uniform):
    def __init__(self, prior=0.5, strength=1.0):
        self.prior, self.strength = prior, strength

    def fit(self, rows):
        n = sum(1 for d in rows if d["legal"][0])
        s = sum(1 for d in rows if d["legal"][0] and d["move"] == 0)
        self.rate = (s + self.strength * self.prior) / (n + self.strength) if n + self.strength else self.prior
        return self

    def p(self, d):
        return self.rate


class Markov(Flat):
    """One rate per previous move (0 straight, 1 turned)."""

    def fit(self, rows):
        self.rate = np.zeros(2)
        for prev in (0, 1):
            n = sum(1 for d in rows if d["legal"][0] and d["prev"] == prev)
            s = sum(1 for d in rows if d["legal"][0] and d["prev"] == prev and d["move"] == 0)
            self.rate[prev] = (s + self.strength * self.prior) / (n + self.strength) if n + self.strength else self.prior
        return self

    def p(self, d):
        return self.rate[d["prev"]]


class MarkovFeatures(Markov):
    """A rate per (previous move, free moves, wall ahead), each cell smoothed toward the Markov rate."""

    def __init__(self, prior=0.5, strength=1.0, parent_strength=10.0):
        super().__init__(prior, strength)
        self.parent_strength = parent_strength

    def fit(self, rows):
        super().fit(rows)
        self.n, self.s = collections.Counter(), collections.Counter()
        for d in rows:
            if d["legal"][0]:
                key = (d["prev"], d["nfree"], wall_bucket(d["wall"]))
                self.n[key] += 1
                self.s[key] += d["move"] == 0
        return self

    def p(self, d):
        key = (d["prev"], d["nfree"], wall_bucket(d["wall"]))
        parent = self.rate[d["prev"]]
        if self.n[key] + self.parent_strength == 0:
            return parent
        return (self.s[key] + self.parent_strength * parent) / (self.n[key] + self.parent_strength)


class OnlineTeam:
    """A base model's rate as the prior for each team and previous move, moved by that team's decisions seen so
    far in the current game (`strength` pseudo-decisions at the prior; a new game starts over)."""

    def __init__(self, base, strength=20.0):
        self.base, self.strength = base, strength
        self.seen = {}

    def fit(self, rows):
        self.base.fit(rows)
        return self

    def _cell(self, d):
        key = (d["game"], d["team"], d["prev"])
        if key not in self.seen:
            self.seen[key] = [0, 0]
        return self.seen[key]

    def p(self, d):
        n, s = self._cell(d)
        return (s + self.strength * self.base.p(d)) / (n + self.strength)

    def observe(self, d):
        if d["legal"][0]:
            cell = self._cell(d)
            cell[0] += 1
            cell[1] += d["move"] == 0


class OnlineShift(OnlineTeam):
    """OnlineTeam that keeps the base model's shape: the team's decisions move every cell of a previous move by one
    shift in log-odds, the gap between the straights seen and the straights the base expected in those same
    situations (`strength` pseudo-decisions, half straight, on both sides). OnlineTeam's average instead pulls
    every cell toward the team's overall rate, so a rider seen on open road is expected to run into walls."""

    def _cell(self, d):
        key = (d["game"], d["team"], d["prev"])
        if key not in self.seen:
            self.seen[key] = [0, 0, 0.0]
        return self.seen[key]

    def p(self, d):
        n, s, e = self._cell(d)
        c = self.strength / 2
        base = min(max(self.base.p(d), 1e-6), 1 - 1e-6)
        shift = np.log((s + c) / (n - s + c)) - np.log((e + c) / (n - e + c))
        return float(1 / (1 + np.exp(-(np.log(base / (1 - base)) + shift))))

    def observe(self, d):
        if d["legal"][0]:
            cell = self._cell(d)
            cell[0] += 1
            cell[1] += d["move"] == 0
            cell[2] += self.base.p(d)


class Net1(Uniform):
    def p(self, d):
        q = d["net"] * d["legal"]
        return float(q[0] / q.sum()) if q.sum() > 0 else 1 / d["nfree"]


def score(model, rows):
    """Mean log-likelihood of the actual moves and top-1 accuracy, observing each decision after predicting it."""
    ll, hits = 0.0, 0
    for d in rows:
        q = distribution(model.p(d), d["legal"])
        ll += np.log(max(q[d["move"]], 1e-9))
        hits += int(np.argmax(q)) == d["move"]
        model.observe(d)
    return ll / len(rows), hits / len(rows), len(rows)


def game_decisions(job):
    """One stored game's decisions, replayed; `sealed` says the rider was already alone in its region (from then on
    it fills, which is the solver's business and another habit: its decisions are kept apart)."""
    record, net = job
    if net is not None:
        from agents.mcts.optimized import nb_net_input, nb_net_policy
        crop, weights = net
    rows = []
    g = archive.load(record["id"])
    n = g["size"]
    names = record.get("seats") or ["self"] * len(g["starts"])
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    prev = np.zeros(len(heads), np.int32)
    sealed = np.zeros(len(heads), np.bool_)
    turn = 0
    while turn < len(moves) and alive.sum() > 1:
        for i in np.flatnonzero(alive):
            if not sealed[i] and nb_isolated(board, heads, alive, i):
                sealed[i] = True
            legal = np.array([board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                    (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0 for m in range(3)])
            if legal.sum() < 2:
                continue
            wall = 0
            while wall < 9 and board[(heads[i, 0] + DR[heading[i]] * (wall + 1)) % n, (heads[i, 1] + DC[heading[i]] * (wall + 1)) % n] == 0:
                wall += 1
            q = None
            if net is not None:
                q = np.asarray(nb_net_policy(weights, nb_net_input(board, heads, heading, alive, i, crop)), float)
            rows.append(dict(game=record["id"], turn=turn, team=names[i], move=int(moves[turn][i]), prev=int(prev[i]),
                             legal=legal, nfree=int(legal.sum()), wall=wall, net=q, sealed=bool(sealed[i])))
        for i in np.flatnonzero(alive):
            prev[i] = 0 if moves[turn][i] == 0 else 1
        turn = nb_step(board, heads, heading, alive, death, turn, moves[turn])
    return rows


def decisions(sources, net=None, limit=None, jobs=1):
    """Every decision of the games of `sources` (the first `limit` games), replayed. Games without seat names
    (self-play) are one team, "self"."""
    taken = collections.Counter()
    work = []
    for r in archive.query():
        if r["source"] not in sources or (limit and taken[r["source"]] >= limit):
            continue
        taken[r["source"]] += 1
        work.append((r, net))
    if jobs > 1:
        import multiprocessing
        with multiprocessing.Pool(jobs) as pool:
            parts = pool.map(game_decisions, work, chunksize=1)
    else:
        parts = [game_decisions(w) for w in work]
    return [row for part in parts for row in part]


def open_game(rows):
    """The decisions of riders not yet sealed off."""
    return [d for d in rows if not d["sealed"]]


def wall_blind(table):
    """The table with every wall distance given the open-road rate (the 9+ bucket) of its (previous move, free
    moves): a rider that does not turn away as a wall comes near."""
    far = len(WALL) - 1
    return {key: table[f"{key.rsplit(',', 1)[0]},{far}"] for key in table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["weekly/2026-11-09", "weekly/2026-11-10", "weekly/2026-11-11"])
    ap.add_argument("--test", nargs="+", default=["weekly/2026-11-12"])
    ap.add_argument("--net", default=str(REPO / "agents" / "mcts" / "weights" / "net1.npz"))
    ap.add_argument("--limit", type=int, help="games per source")
    ap.add_argument("--export", help="write the markov+features table fitted on train AND test games here (.json)")
    ap.add_argument("--open-only", action="store_true", help="only the decisions of riders not yet sealed off")
    ap.add_argument("--wall-blind", help="also write the exported table without its wall distance here (.json)")
    ap.add_argument("--no-net", action="store_true", help="leave net1 out (much faster; enough for --export)")
    ap.add_argument("--jobs", type=int, default=1, help="games replayed in parallel")
    a = ap.parse_args()
    net = None
    if not a.no_net:
        from agents.mcts.standard import load_net
        net = load_net(a.net)
    train, test = decisions(set(a.train), net, a.limit, a.jobs), decisions(set(a.test), net, a.limit, a.jobs)
    if a.open_only:
        every = len(train) + len(test)
        train, test = open_game(train), open_game(test)
        print(f"open game only: {len(train) + len(test)} of {every} decisions kept")
    print(f"train {len(train)} decisions ({len(a.train)} days), test {len(test)} ({a.test}); "
          f"three free in test: {sum(d['nfree'] == 3 for d in test)}")
    models = {"uniform": Uniform(), "flat": Flat(), "markov": Markov(), "markov+team online": OnlineTeam(Markov()),
              "markov+features": MarkovFeatures(), "markov+features+team online": OnlineTeam(MarkovFeatures()),
              "markov+features+team shift": OnlineShift(MarkovFeatures()), "net1": Net1()}
    if a.export:
        m = MarkovFeatures().fit(train + test)
        table = {f"{prev},{nfree},{b}": m.p(dict(prev=prev, nfree=nfree, wall=WALL[b][0], legal=np.ones(3, bool)))
                 for prev in (0, 1) for nfree in (2, 3) for b in range(1, len(WALL))}
        import json
        head = dict(sources=a.train + a.test, decisions=len(train) + len(test), open_only=a.open_only,
                    markov=m.rate.tolist(), wall_buckets=[list(w) for w in WALL[1:]],
                    key="prev(0 straight,1 turned),free moves,wall bucket -> P(straight)")
        Path(a.export).write_text(json.dumps(dict(head, table=table), indent=1))
        print(f"table written to {a.export}")
        if a.wall_blind:
            Path(a.wall_blind).write_text(json.dumps(dict(head, wall_blind=True, table=wall_blind(table)), indent=1))
            print(f"wall-blind table written to {a.wall_blind}")
    if a.no_net:
        del models["net1"]
    print(f"{'model':30s} {'log-lik':>8s} {'acc':>6s} | three free: {'log-lik':>8s} {'acc':>6s}")
    for name, m in models.items():
        m.fit(train)
        ll, acc, _ = score(m, test)
        m.seen = {} if hasattr(m, "seen") else None
        ll3, acc3, _ = score(m, [d for d in test if d["nfree"] == 3])
        print(f"{name:30s} {ll:8.4f} {acc:6.3f} | {ll3:8.4f} {acc3:6.3f}")
    shown = [k for k in ("flat", "markov", "markov+team online", "markov+features", "net1") if k in models]
    print("\nper team on the test days (log-lik): " + " · ".join(shown))
    teams = sorted({d["team"] for d in test})
    for t in teams:
        sel = [d for d in test if d["team"] == t]
        out = []
        for k in shown:
            m = models[k]
            if hasattr(m, "seen"):
                m.seen = {}
            out.append(score(m, sel)[0])
        print(f"  {t:28s} n={len(sel):6d}  " + "  ".join(f"{v:7.4f}" for v in out))


if __name__ == "__main__":
    main()
