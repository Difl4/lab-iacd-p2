"""Seeded tournaments of play() functions on the reference engine — the evidence for every claim.

    from tron.evaluate import evaluate
    report = evaluate({"mine": "agents.mine.play:play", "greedy": "agents.greedy_space.play:play"},
                      lineup=["mine", "greedy", "greedy", "greedy"], games=200, size=128, seed=0)
    print(report)

Each game seats the `lineup` (agent names, one per rider; start positions are shuffled by the engine)
and uses seed `seed + game`, so two runs with the same arguments play the same games. Moves follow the
tournament's rules: a timeout, exception or illegal answer plays forward and counts as an incident.
Games run in parallel over `workers` processes; agents are given as "module:function" strings (or
module-level functions) so each worker can import them.

From the shell, seats are "module:function" strings, one per rider (a name may repeat):

    python -m tron.evaluate agents.mine.play:play agents.greedy_space.play:play agents.greedy_space.play:play --games 200

Per agent the report gives the mean rank with a bootstrap 95% interval, the share of games won (rank
1 or a shared first place), mean turns survived, time per move (median, 99th percentile, max) and
incidents. Ranks of one agent seated several times in a game are pooled.

Split over machines: each plays its own seeds and saves its games, then one report pools them.

    python -m tron.evaluate SEATS... --games 48 --seed 0  --out a.json     # machine A
    python -m tron.evaluate SEATS... --games 48 --seed 48 --out b.json     # machine B
    python -m tron.evaluate --merge a.json b.json
"""

import argparse
import hashlib
import importlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tron.engine import TronGame, ask_agent


def _root():
    return Path(__file__).resolve().parents[1]


def code_fingerprint(root=None):
    """A hash of every .py file under tron/ and agents/: runs pooled across machines must share it."""
    root = Path(root) if root else _root()
    digest = hashlib.sha256()
    for folder in ("tron", "agents"):
        for path in sorted((root / folder).rglob("*.py")):
            if "__pycache__" not in path.parts:
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def load(agent):
    """A play() function from a callable or a "module:function" string."""
    if callable(agent):
        return agent
    module, _, name = agent.partition(":")
    return getattr(importlib.import_module(module), name or "play")


def play_one(agents, size, max_turns, seed, timeout):
    """One game; returns per seat: rank, death turn (or the last turn), move times, incidents."""
    plays = [load(a) for a in agents]
    game = TronGame(n_riders=len(plays), size=size, max_turns=max_turns, seed=seed)
    times = [[] for _ in plays]
    while not game.over:
        moves = {}
        for rider in game.alive:
            moves[rider.index], elapsed = ask_agent(plays[rider.index], game, rider.index, timeout)
            times[rider.index].append(elapsed)
        game.step(moves)
    ranks = dict((r.index, rank) for r, rank in game.ranking())
    return [{"rank": ranks[r.index], "survived": r.death_turn or game.turn, "times": times[r.index],
             "incidents": r.incidents} for r in game.riders]


def _play_seeded(args):
    return play_one(*args)


@dataclass
class AgentReport:
    name: str
    ranks: list = field(default_factory=list)
    survived: list = field(default_factory=list)
    times: list = field(default_factory=list)
    incidents: int = 0
    riders: int = 0

    def mean_rank(self):
        return float(np.mean(self.ranks))

    def rank_interval(self, resamples=2000, seed=0):
        """Bootstrap 95% interval of the mean rank."""
        ranks = np.asarray(self.ranks)
        rng = np.random.default_rng(seed)
        means = ranks[rng.integers(0, len(ranks), (resamples, len(ranks)))].mean(axis=1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    def win_rate(self):
        return float(np.mean(np.asarray(self.ranks) < 2))

    def time_ms(self):
        t = np.asarray(self.times) * 1e3
        return (float(np.median(t)), float(np.percentile(t, 99)), float(t.max())) if len(t) else (0, 0, 0)


@dataclass
class Report:
    agents: dict
    games: int
    lineup: list
    size: int = 0
    max_turns: int = 0
    seeds: list = field(default_factory=list)
    results: list = field(default_factory=list)    # per game, per seat: what play_one returned
    code: str = ""                                  # code_fingerprint() of the tree that played them

    def save(self, path):
        """Every game as played, so runs on several machines (disjoint seeds) can be merged."""
        data = {"lineup": self.lineup, "size": self.size, "max_turns": self.max_turns,
                "seeds": self.seeds, "results": self.results, "code": self.code}
        with open(path, "w") as f:
            json.dump(data, f)

    def __str__(self):
        w = max(16, *(len(name) + 2 for name in self.agents))
        lines = [f"{self.games} games, lineup {self.lineup}",
                 f"{'agent':<{w}}{'mean rank':>10}{'95% CI':>18}{'wins':>8}{'survived':>10}"
                 f"{'ms p50/p99/max':>22}{'incidents':>11}"]
        for a in sorted(self.agents.values(), key=AgentReport.mean_rank):
            lo, hi = a.rank_interval()
            p50, p99, mx = a.time_ms()
            lines.append(f"{a.name:<{w}}{a.mean_rank():>10.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}"
                         f"{a.win_rate():>8.1%}{np.mean(a.survived):>10.0f}"
                         f"{f'{p50:.2f}/{p99:.2f}/{mx:.2f}':>22}{a.incidents:>11}")
        incidents = sum(a.incidents for a in self.agents.values())
        if incidents:
            lines.append(f"WARNING: {incidents} moves timed out, raised or were illegal and were played as "
                         "forward: these ranks do not measure the agents as written.")
        return "\n".join(lines)


def evaluate(agents, lineup, games=100, size=128, max_turns=2000, seed=0, timeout=1.0, workers=None):
    """Play `games` seeded games of `lineup` and report per agent (see the module docstring)."""
    missing = set(lineup) - set(agents)
    if missing:
        raise ValueError(f"lineup names unknown agents: {sorted(missing)}")
    seats = [agents[name] for name in lineup]
    jobs = [(seats, size, max_turns, seed + g, timeout) for g in range(games)]
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        results = [_play_seeded(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_play_seeded, jobs, chunksize=max(1, games // (4 * workers))))
    return _report(list(lineup), size, max_turns, [seed + g for g in range(games)], results, code_fingerprint())


def _report(lineup, size, max_turns, seeds, results, code):
    report = {name: AgentReport(name) for name in dict.fromkeys(lineup)}
    for result in results:
        for name, seat in zip(lineup, result):
            a = report[name]
            a.ranks.append(seat["rank"])
            a.survived.append(seat["survived"])
            a.times.extend(seat["times"])
            a.incidents += seat["incidents"]
            a.riders += 1
    return Report(report, len(results), lineup, size, max_turns, seeds, results, code)


def load_report(path):
    with open(path) as f:
        d = json.load(f)
    return _report(d["lineup"], d["size"], d["max_turns"], d["seeds"], d["results"], d.get("code", ""))


def merge(reports):
    """One report from runs of the same lineup and board on disjoint seeds, games in seed order.

    The code must match (code_fingerprint); the agents' environment variables are not recorded, so pooling
    runs of differently configured agents is the caller's mistake to avoid."""
    first = reports[0]
    for r in reports[1:]:
        if (r.lineup, r.size, r.max_turns) != (first.lineup, first.size, first.max_turns):
            raise ValueError("cannot pool different lineups, board sizes or turn limits")
        if r.code != first.code:
            raise ValueError(f"cannot pool runs of different code ({first.code} vs {r.code})")
    seeds = [s for r in reports for s in r.seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("the runs share seeds: the same game would count twice")
    games = sorted(zip(seeds, (g for r in reports for g in r.results)), key=lambda x: x[0])
    return _report(first.lineup, first.size, first.max_turns, [s for s, _ in games], [g for _, g in games],
                   first.code)


def main():
    ap = argparse.ArgumentParser(description="seeded tournament of play() functions on the reference engine")
    ap.add_argument("seats", nargs="*", help='one "module:function" per rider, e.g. play:play')
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--max-turns", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", help="save every game to this JSON file, for --merge")
    ap.add_argument("--merge", nargs="+", metavar="FILE", help="pool saved runs (disjoint seeds) into one report")
    a = ap.parse_args()
    if a.merge:
        report = merge([load_report(path) for path in a.merge])
    else:
        if not a.seats:
            ap.error("give the seats, or --merge files")
        agents = {seat: seat for seat in a.seats}
        report = evaluate(agents, a.seats, games=a.games, size=a.size, max_turns=a.max_turns, seed=a.seed,
                          timeout=a.timeout, workers=a.workers)
    if a.out:
        report.save(a.out)
    print(report)


if __name__ == "__main__":
    main()
