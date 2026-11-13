"""The generation loop (Expert Iteration): the search guided by the best net plays games, a fresh net is
trained on every game so far, and it replaces the best only if it ranks better in seeded games.

    python -m agents.mcts.train.loop --root data/loop --generations 10 --start-net agents/mcts/weights/net0.npz \\
        --seed-data data/pilot

Each generation g writes root/gen_<g>/: games/ (the generator's shards, played with the best net),
candidate.npz (the net trained on --seed-data and every generation's games), train.json (its held-out
accuracy) and gate.json (the paired rank difference, candidate against best, each as the MCTS seat in the
same seeded games against a field of greedy_space). root/state.json holds the last generation done and the
best net. Every step is skipped when its output exists, so the loop resumes where it stopped.

root/settings.json, read before every generation, changes a running loop without restarting it:
{"check_opponents": r} asks for the opponent model (simulated opponents within r cells move by the net):
as soon as there is a best net, one paired check (the same net, with and without the model, the same
seeds) decides, and the verdict is written back as "opponents" (r, or 0 if the model ranked worse).
{"opponents": r} sets it directly. Each game file records the radius it was played with.
{"games_growth": x}: generation g plays --games × x^(g-1) games, so with x = 2 every generation doubles
the data (the pilot's learning curve gained per doubling) and each candidate differs from the best.
{"budgets": [low, high]}: each rider in a generation's games searches with its own budget, log-uniform in
[low, high] (generate.py); with {"weak_riders": k} only k riders do, the others at --iterations;
{"policy_min_iterations": m}: the candidate's policy learns only from searches
of at least m iterations (its value from every sample), over all the data, older generations included.
{"train_generations": n}: a candidate trains on the last n generations' games only (no seed data); without
it, on the seed data and every generation.
{"gate": {"pairs": p, "field": f}}: the gate seats best and candidate in the same games, p seats each plus a
field (f greedy_space riders, or a list of agent specs, e.g. minimax), and scores best's mean rank - candidate's
per game; without it, each net is gated alone in a field of greedy_space, in separate runs. "clock": true plays
the gate as the tournament does, 1 s per move with one tree per seat (no pinned iterations, the evaluation's move
timeout at 1 s); "stop_sealed": true plays the open game only (tron.evaluate --stop-sealed).
{"straight": path}: every simulated opponent the net does not move keeps straight on by this table
(agents/mcts/train/table.py), in the generated games and in the gate; {"straight": "refit"} fits the table anew
for each generation on the games of the one before (gen_<g>/straight.json; the first generation, with no games
yet, takes {"straight_start": path}), so the search's picture of the other riders follows the riders the last
net made. {"wall_blind_share": x}: that share of a generation's games plays with the table blind to walls.
{"ladder": path | "refit"} does the same with a history table (agents/mcts/train/ladder.py: each simulated
opponent's own run length, turn sides and walls around it) instead of the straight-on one: "refit" fits
gen_<g>/ladder.npz on the games of the generation before ({"ladder_start": path} for the first), at rung
{"ladder_rung": r} (default the finest), with the walls to each side when {"ladder_sides": true}. Not both.
{"others": [spec, ...], "others_time": t}: that many seats of every generated game are played by those agents
(generate.py: e.g. the minimax ones, at t seconds a move), so the games are not all our own riders.
{"raw_check": {"iterations": i, "games": n}}: after training, best and candidate also meet at i iterations a
move (gen_<g>/raw.json; seats as the head-to-head gate's, or 8 pairs and one greedy_space). It decides nothing:
it says whether the candidate itself got better (a gain with almost no search) apart from what the search adds,
which is how a stalled loop is told from a net that learned and a search that hides it.
{"warm_start": lr}: a candidate starts from the best net's weights (none yet: random) and trains at learning rate
lr, so a small generation moves the best net instead of having to rebuild it from too few games.
A candidate becomes best only when the 95% interval's lower bound of its paired gain is above --margin: a mean
above it is not enough (gen 2 was promoted on +0.40 [-0.06, +0.86]).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from agents.mcts.train import train as T
from agents.mcts.train.generate import generate

SEED_BLOCK = 1_000_000      # generation g uses seeds g * SEED_BLOCK + ...: above the pilot's, never shared
FIELD_AGENT = "agents.greedy_space.play:play"


def game_seeds(g, n):
    return range(g * SEED_BLOCK, g * SEED_BLOCK + n)


def eval_seeds(g, n):
    return range(g * SEED_BLOCK + SEED_BLOCK // 2, g * SEED_BLOCK + SEED_BLOCK // 2 + n)


def check_seeds(g, n):
    return range(g * SEED_BLOCK + 3 * SEED_BLOCK // 4, g * SEED_BLOCK + 3 * SEED_BLOCK // 4 + n)


def raw_seeds(g, n):
    return range(g * SEED_BLOCK + 7 * SEED_BLOCK // 8, g * SEED_BLOCK + 7 * SEED_BLOCK // 8 + n)


def paired(old_ranks, new_ranks, resamples=2000, seed=0):
    """Mean of old rank - new rank over the same games (positive: the new net ranks better), with a
    bootstrap 95% interval."""
    d = np.asarray(old_ranks, float) - np.asarray(new_ranks, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (resamples, len(d)))].mean(axis=1)
    return {"mean": float(d.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5)), "games": len(d)}


def _seat_ranks(net, out, seeds, size, field, iterations, threads, puct, workers, opponents=0, straight=None,
                ladder=None):
    """The MCTS seat's rank in each game, searching with `net` ("" for none) at pinned iterations."""
    env = dict(os.environ, MCTS_NET=net, MCTS_ITERATIONS=str(iterations), MCTS_THREADS=str(threads),
               MCTS_PUCT=str(puct), MCTS_OPPONENTS=str(opponents), MCTS_STRAIGHT=straight if net and straight else "",
               MCTS_LADDER=ladder if net and ladder else "", MCTS_COUNT="")
    seats = ["agents.mcts.play:play"] + [FIELD_AGENT] * field
    subprocess.run([sys.executable, "-m", "tron.evaluate", *seats, "--games", str(len(seeds)), "--size", str(size),
                    "--seed", str(seeds[0]), "--workers", str(workers), "--timeout", "60", "--out", str(out)],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    return [game[0]["rank"] for game in json.loads(Path(out).read_text())["results"]]


def gate(best, candidate, folder, seeds, size, field, iterations, threads, puct, workers, opponents=0, straight=None,
         ladder=None):
    old = _seat_ranks(best, folder / "gate_best.json", seeds, size, field, iterations, threads, puct, workers,
                      opponents, straight, ladder)
    new = _seat_ranks(candidate, folder / "gate_candidate.json", seeds, size, field, iterations, threads, puct,
                      workers, opponents, straight, ladder)
    return paired(old, new)


def head_to_head(best, candidate, folder, seeds, size, pairs, field, iterations, threads, puct, workers,
                 opponents=0, clock=False, stop_sealed=False, straight=None, ladder=None):
    """Best and candidate in the same games, `pairs` seats each side by side plus `field` greedy_space riders;
    each net takes the first seat of every pair in half the games. Per game: best's mean rank - candidate's."""
    seeds = list(seeds)
    env = {k: v for k, v in os.environ.items() if k not in ("MCTS_ITERATIONS", "MCTS_BUDGET_S")}
    env.update(MCTS_NET=best, MCTS_NET_B=candidate, MCTS_THREADS=str(threads), MCTS_PUCT=str(puct),
               MCTS_OPPONENTS=str(opponents), MCTS_OPPONENTS_B=str(opponents),
               MCTS_STRAIGHT=straight if best and straight else "", MCTS_STRAIGHT_B=straight or "",
               MCTS_LADDER=ladder if best and ladder else "", MCTS_LADDER_B=ladder or "",
               MCTS_COUNT="", MCTS_COUNT_B="")
    if not clock:
        env["MCTS_ITERATIONS"] = str(iterations)
    field_seats = [FIELD_AGENT] * field if isinstance(field, int) else list(field)
    options = ["--timeout", "1" if clock else "60", *(["--stop-sealed"] if stop_sealed else [])]
    old, new = [], []
    for name, part, pair in (("ab", seeds[:len(seeds) // 2], ("agents.mcts.play:play", "agents.mcts.play:play_b")),
                             ("ba", seeds[len(seeds) // 2:], ("agents.mcts.play:play_b", "agents.mcts.play:play"))):
        if not part:
            continue
        out = Path(folder) / f"gate_h2h_{name}.json"
        seats = [*pair] * pairs + field_seats
        subprocess.run([sys.executable, "-m", "tron.evaluate", *seats, "--games", str(len(part)), "--size",
                        str(size), "--seed", str(part[0]), "--workers", str(workers), *options, "--out",
                        str(out)], env=env, check=True, stdout=subprocess.DEVNULL)
        for game in json.loads(out.read_text())["results"]:
            old.append(np.mean([game[i]["rank"] for i, s in enumerate(seats) if s == "agents.mcts.play:play"]))
            new.append(np.mean([game[i]["rank"] for i, s in enumerate(seats) if s == "agents.mcts.play:play_b"]))
    return paired(old, new)


def compare_opponents(net, radius, folder, seeds, size, field, iterations, threads, puct, workers):
    """The same net with simulated opponents at random against opponents within `radius` moving by it."""
    folder.mkdir(parents=True, exist_ok=True)
    off = _seat_ranks(net, folder / "random.json", seeds, size, field, iterations, threads, puct, workers, 0)
    on = _seat_ranks(net, folder / "modelled.json", seeds, size, field, iterations, threads, puct, workers, radius)
    return paired(off, on)


def _settings(root):
    path = Path(root) / "settings.json"
    return json.loads(path.read_text()) if path.exists() else {}


def games_for(root, g, games):
    """Games generation g plays: --games, grown by settings.json's games_growth per generation."""
    return int(games * float(_settings(root).get("games_growth", 1)) ** (g - 1))


def budget_settings(root):
    """(budgets, weak_riders, policy_min_iterations) for the next generation, from root/settings.json."""
    settings = _settings(root)
    budgets, weak = settings.get("budgets"), settings.get("weak_riders")
    return ((tuple(budgets) if budgets else None), (int(weak) if weak is not None else None),
            int(settings.get("policy_min_iterations", 0)))


def train_window(root):
    """Generations a candidate trains on, from root/settings.json's "train_generations"; None: all, seed data too."""
    n = _settings(root).get("train_generations")
    return int(n) if n else None


def warm_start(root):
    """The learning rate of a candidate that starts from the best net, from root/settings.json's "warm_start"; None:
    candidates start from random weights."""
    lr = _settings(root).get("warm_start")
    return float(lr) if lr else None


def gate_settings(root):
    """(pairs, field) of the head-to-head gate from root/settings.json's "gate"; None: the greedy-field gate.
    field: a number of greedy_space riders, or a list of agent specs."""
    gate_ = _settings(root).get("gate")
    if not gate_:
        return None
    field = gate_["field"]
    return int(gate_["pairs"]), (int(field) if isinstance(field, (int, float)) else list(field))


def gate_options(root):
    """The head-to-head gate's clock / stop_sealed switches from root/settings.json's "gate" (absent: off)."""
    gate_ = _settings(root).get("gate") or {}
    return {k: bool(gate_[k]) for k in ("clock", "stop_sealed") if k in gate_}


def straight_for(root, g):
    """(table file, wall-blind share) generation g plays and gates with, from root/settings.json's "straight"
    (None: no table). "refit": fitted on the games of generation g - 1 and written to gen_<g>/straight.json;
    with no earlier games, "straight_start"."""
    settings = _settings(root)
    choice = settings.get("straight")
    if not choice:
        return None, 0.0
    share = float(settings.get("wall_blind_share", 0.0))
    if choice != "refit":
        return str(choice), share
    before = Path(root) / f"gen_{g - 1:03d}" / "games"
    if g <= 1 or not any(before.glob("seed_*.npz")):
        if not settings.get("straight_start"):
            raise ValueError('"straight": "refit" needs "straight_start" for a generation with no games before it')
        return str(settings["straight_start"]), share
    path = Path(root) / f"gen_{g:03d}" / "straight.json"
    if not path.exists():
        from agents.mcts.train import table
        fitted, decisions, games = table.fit_folders([before])
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write(fitted, path, sources=[str(before)], decisions=decisions, games=games, open_only=True)
    return str(path), share


def ladder_for(root, g):
    """The history table file generation g plays and gates with, from root/settings.json's "ladder" (None: none);
    "refit": fitted on the games of generation g - 1 and written to gen_<g>/ladder.npz, with no earlier games
    "ladder_start". The wall-blind share is straight_for's."""
    settings = _settings(root)
    choice = settings.get("ladder")
    if not choice:
        return None
    if settings.get("straight"):
        raise ValueError('"straight" and "ladder" in the settings: one model of the simulated opponents, not two')
    if choice != "refit":
        return str(choice)
    before = Path(root) / f"gen_{g - 1:03d}" / "games"
    if g <= 1 or not any(before.glob("seed_*.npz")):
        if not settings.get("ladder_start"):
            raise ValueError('"ladder": "refit" needs "ladder_start" for a generation with no games before it')
        return str(settings["ladder_start"])
    path = Path(root) / f"gen_{g:03d}" / "ladder.npz"
    if not path.exists():
        from agents.mcts.train import ladder
        rung = settings.get("ladder_rung")
        table, decisions, games = ladder.fit_folders([before], None if rung is None else int(rung),
                                                     bool(settings.get("ladder_sides")))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("ladder.tmp.npz")
        np.savez_compressed(tmp, table=table, decisions=decisions, games=games, sources=str(before))
        os.replace(tmp, path)
    return str(path)


def others_settings(root):
    """(agent specs, seconds a move) of the seats other agents play in generated games ("others", "others_time")."""
    settings = _settings(root)
    t = settings.get("others_time")
    return list(settings.get("others", [])), (float(t) if t is not None else None)


def wall_blind_share(root):
    return float(_settings(root).get("wall_blind_share", 0.0))


def raw_check_settings(root):
    """(iterations, games) of the low-search check from root/settings.json's "raw_check"; None: not asked."""
    check = _settings(root).get("raw_check")
    return (int(check["iterations"]), int(check["games"])) if check else None


def opponents_for(root, g, best, eval_games, size, eval_field, eval_iterations, eval_threads, puct, workers,
                  default=0):
    """The opponent radius generation g plays with, from root/settings.json (see the module docstring)."""
    path = Path(root) / "settings.json"
    if not path.exists():
        return default
    settings = json.loads(path.read_text())
    if "opponents" in settings:
        return int(settings["opponents"])
    radius = int(settings.get("check_opponents", 0))
    if radius <= 0 or not best:
        return default
    result = compare_opponents(best, radius, Path(root) / f"opponents_check_{g:03d}", check_seeds(g, eval_games),
                               size, eval_field, eval_iterations, eval_threads, puct, workers)
    settings["opponents_check"] = result
    settings["opponents"] = radius if result["mean"] >= 0 else 0
    path.write_text(json.dumps(settings))
    return settings["opponents"]


def run_generation(root, g, best, seed_data, games, riders, size, iterations, window, crop, hidden, epochs,
                   eval_games, eval_field, eval_iterations, eval_threads, workers, test_every, puct=1.0,
                   margin=0.0, opponents=0, budgets=None, policy_min_iterations=0, weak=None, head_to_head_gate=None, gate_options=None,
                   train_generations=None, straight=None, wall_blind_share=0.0, raw_check=None, warm_lr=None,
                   ladder=None, others=(), others_time=None):
    root = Path(root)
    gen = root / f"gen_{g:03d}"
    seeds = game_seeds(g, games)
    shards = gen / "games"
    if not all((shards / f"seed_{s:06d}.npz").exists() for s in seeds):
        generate(seeds, shards, workers, riders=riders, size=size, iterations=iterations, window=window,
                 net=best, puct=puct, opponents=opponents, budgets=budgets, weak=weak,
                 straight=straight if best else None, wall_blind_share=wall_blind_share,
                 ladder=ladder if best else None, others=list(others), others_time=others_time)
    candidate = gen / "candidate.npz"
    if not candidate.exists():
        first = max(1, g - train_generations + 1) if train_generations else 1
        folders = [*([] if train_generations else seed_data),
                   *(root / f"gen_{k:03d}" / "games" for k in range(first, g + 1))]
        train, test = T.load([f for f in folders if Path(f).exists()], crop, test_every)
        warm = warm_lr is not None and bool(best)
        model = T.fit(train, tuple(hidden), epochs, policy_min_iterations=policy_min_iterations,
                      **({"init": best, "lr": warm_lr} if warm else {}))
        scores = T.evaluate(model, train, test, policy_min_iterations)
        (gen / "train.json").write_text(json.dumps({**scores, "policy_min_iterations": policy_min_iterations,
                                                    "train_generations": train_generations,
                                                    "started_from": best if warm else "", "lr": warm_lr if warm else 1e-3}))
        tmp = gen / "candidate.tmp.npz"
        T.export(model.cpu(), crop, tmp)
        os.replace(tmp, candidate)
    raw = gen / "raw.json"
    if raw_check and best and not raw.exists():
        (gen / "raw").mkdir(exist_ok=True)
        pairs, field = head_to_head_gate or (8, 1)
        result = head_to_head(best, str(candidate), gen / "raw", raw_seeds(g, raw_check[1]), size, pairs, field,
                              raw_check[0], 1, puct, workers, opponents=opponents, stop_sealed=True,
                              straight=straight, ladder=ladder)
        raw.write_text(json.dumps({**result, "iterations": raw_check[0]}))
    report = gen / "gate.json"
    if not report.exists():
        if head_to_head_gate:
            result = head_to_head(best, str(candidate), gen, eval_seeds(g, eval_games), size, *head_to_head_gate,
                                  eval_iterations, eval_threads, puct, workers, opponents=opponents,
                                  straight=straight, ladder=ladder, **(gate_options or {}))
            result["gate"] = "head_to_head"
        else:
            result = gate(best, str(candidate), gen, eval_seeds(g, eval_games), size, eval_field, eval_iterations,
                          eval_threads, puct, workers, opponents=opponents, straight=straight, ladder=ladder)
        result["opponents"] = opponents
        result["straight"] = straight or ""
        result["ladder"] = ladder or ""
        result["accepted"] = result["low"] > margin
        result["rule"] = "lower bound"
        report.write_text(json.dumps(result))
    result = json.loads(report.read_text())
    state = {"generation": g, "best": str(candidate) if result["accepted"] else best}
    (root / "state.json").write_text(json.dumps(state))
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--generations", type=int, required=True, help="run until this generation is done")
    ap.add_argument("--start-net", default="", help="the first best net (default: none, plain UCB1)")
    ap.add_argument("--seed-data", nargs="*", default=[], help="shard folders trained on in every generation")
    ap.add_argument("--games", type=int, default=100, help="games per generation")
    ap.add_argument("--riders", type=int, default=17)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=800, help="per move in the generated games")
    ap.add_argument("--window", type=int, default=31)
    ap.add_argument("--crop", type=int, default=15)
    ap.add_argument("--hidden", type=int, nargs=2, default=[256, 128])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--test-every", type=int, default=10)
    ap.add_argument("--puct", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.0, help="mean rank gain a candidate needs to be kept")
    ap.add_argument("--eval-games", type=int, default=48)
    ap.add_argument("--eval-field", type=int, default=16, help="greedy_space riders beside the MCTS seat")
    ap.add_argument("--eval-iterations", type=int, default=800, help="per move and tree in the gate")
    ap.add_argument("--eval-threads", type=int, default=1, help="trees per move in the gate")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--opponents", type=int, default=0, help="opponent radius when settings.json sets none")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"generation": 0, "best": a.start_net}
    for g in range(state["generation"] + 1, a.generations + 1):
        opponents = opponents_for(root, g, state["best"], a.eval_games, a.size, a.eval_field, a.eval_iterations,
                                  a.eval_threads, a.puct, a.workers, default=a.opponents)
        budgets, weak, policy_min_iterations = budget_settings(root)
        straight, _ = straight_for(root, g)
        ladder = ladder_for(root, g)
        state = run_generation(root, g, state["best"], a.seed_data, games_for(root, g, a.games), a.riders, a.size, a.iterations,
                               a.window, a.crop, a.hidden, a.epochs, a.eval_games, a.eval_field,
                               a.eval_iterations, a.eval_threads, a.workers, a.test_every, a.puct, a.margin,
                               opponents, budgets, policy_min_iterations, weak, gate_settings(root),
                               train_generations=train_window(root), gate_options=gate_options(root),
                               straight=straight, wall_blind_share=wall_blind_share(root),
                               raw_check=raw_check_settings(root), warm_lr=warm_start(root), ladder=ladder,
                               **dict(zip(("others", "others_time"), others_settings(root))))
        gate_report = json.loads((root / f"gen_{g:03d}" / "gate.json").read_text())
        print(f"generation {g}: candidate - best rank gain {gate_report['mean']:+.2f} "
              f"[{gate_report['low']:+.2f}, {gate_report['high']:+.2f}] over {gate_report['games']} games; "
              f"best is {state['best'] or 'plain UCB1'}", flush=True)


if __name__ == "__main__":
    main()
