"""Training data for the MCTS network: seeded games where every rider is the MCTS.

    python -m agents.mcts.train.generate --seeds 0 200 --out data/mcts --iterations 800 [--net N.npz]

One .npz per game seed, so machines can split the seeds and the files pool by copying. A sample is a
move where the rider searched (moves the endgame fill played are not samples):

    window    (N, 3, k, k) uint8   tron.optimized.batch.nb_batch_windows: the rider facing up
    visits    (N, 3) int32         root visits per move (forward, left, right): the policy target
    q         (N, 3) float32       root mean value per move (0 for an unvisited move)
    value     (N,) float32         the rider's final rank, normalised to 1 = won, 0 = first out
    territory (N,) float32         the search's leaf value at the root position (an auxiliary target)
    turn, rider, alive_count (N,)
    iterations (N,) int32          the searching rider's budget: a cheap search's visits are a poor label
    kind (N,) int8                 WEAK (a weak rider's search), FAST (a capped move that only moves the game on) or
                                   FULL (a full search: what the policy should learn from)

and per game: moves (T, R) int8 every rider's move each turn, isolated (T, R) bool, final_ranks (R,),
budgets (R,) each rider's iterations per move, obstacles (n, n) uint8 the cells filled before turn 0 with their
obstacle_kind (agents/mcts/train/obstacles.py; "none": the empty torus), and who played it: net (the weights file the search took
its PUCT priors from, "" for none), puct, opponents (the radius within which simulated opponents
moved by the net; 0: at random), straight (the table file the other simulated opponents moved by, "" for
none) with straight_kind ("table", or "wall_blind" for a game played with the table blind to walls), ladder and
ladder_kind likewise for a history table, and seed.

With `straight` (a table file: agents/mcts/train/table.py) every simulated opponent the net does not move keeps
straight on with the table's probability for its previous move, its free moves and the wall ahead; the game
gives the search each rider's real previous move. A share `wall_blind_share` of the games, drawn by the seed,
plays with the table blind to walls instead, so that lines where a rider closes a gap stay in the data.
With `ladder` (a history table: agents/mcts/train/ladder.py) the simulated opponents draw left, straight or right
from it instead, each with its real history of the game so far (run length, last two turn sides, the run before),
and the wall-blind share plays with the table blind to the walls ahead and to the sides (ladder.wall_blind).

With `others` (agent specs "module:function", e.g. Manuel's minimax agents) that many seats, drawn by the seed, are
played by those agents through the play() protocol instead of our search: a field that is not all our own riders.
Their moves are recorded like any rider's, but they give no samples, and our search models them like the others.
`others_time` sets the minimax agents' seconds a move (agents/mm_paranoid_all/search.py's TIME_LIMIT, which the
other mm_* agents read too); they search by the clock, so a loaded machine plays them weaker.

With `budgets=(low, high)` riders search with their own budget for the whole game, drawn log-uniformly
from [low, high] by the seed: every rider, or with `weak=k` only k riders the seed picks, the others at
`iterations`. Weak riders blunder, and strong ones find the move that punishes it. Without it every
rider searches `iterations`.

With `caps` (playout caps, as KataGo's playout cap randomisation) a strong rider's move is a full search with
probability caps["full"] (one share, or a pair: in the opening, later), drawn from the seed, the turn and the rider: caps["opening"] iterations while at most
two riders have died, caps["later"] after; every other move is a fast search of caps["fast"] that only moves the
game on. With caps["trees"] = k a full search is k trees of the budget / k each, their visits summed and the move
the most visited (the tournament's root parallelism). Each sample says which (`kind`), so training takes its policy
targets from full searches only. The
openings get more search because that is where a cheap search disagrees most with a deep one.
"""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from agents.mcts.optimized import (nb_best_move, nb_endgame_move, nb_leaf_value, nb_search, nb_search_net,
                                   new_tree)
from agents.mcts.standard import LEAF_LIFE, LEAF_TERRITORY, history_step, load_net, new_history, read_ladder, read_table
from agents.mcts.train import ladder as history_table
from agents.mcts.train.table import wall_blind
from agents.mcts.value import load_value
from agents.mcts.train.obstacles import layout
from tron.engine import DIRECTIONS, MOVES, TronGame
from tron.encoding import from_game
from tron.optimized.batch import CHANNELS, nb_batch_windows
from tron.optimized.rules import nb_over, nb_ranks, nb_step

CAPACITY = 1 << 15


def _tree_seed(seed, turn, rider):
    return (seed * 1_000_003 + turn) * 64 + rider


WEAK, FAST, FULL = 0, 1, 2


def rider_budgets(seed, riders, iterations, budgets=None, weak=None):
    """Iterations per move for each rider: `iterations`, or log-uniform in `budgets` (low, high) for all
    riders or for `weak` of them."""
    out = np.full(riders, iterations, np.int32)
    if budgets is None:
        return out
    low, high = budgets
    rng = np.random.default_rng([seed, 0xB0D6E7])
    who = np.arange(riders) if weak is None else rng.choice(riders, weak, replace=False)
    out[who] = np.rint(np.exp(rng.uniform(np.log(low), np.log(high), len(who))))
    return out


def play_game(seed, riders=17, size=128, iterations=800, window=31, max_turns=2000, net=None, puct=1.0,
              opponents=0, budgets=None, weak=None, obstacles="none", obstacle_games=None, caps=None, value=None,
              straight=None, wall_blind_share=0.0, ladder=None, others=(), others_time=None, leaf="territory",
              hostile=(0, 0.0), rollout=0):
    """One game of self-play. leaf, hostile (k, q) and rollout set the search as MCTS_LEAF, MCTS_HOSTILE and
    MCTS_ROLLOUT do in play() (experiments/2026-11-17-kept-space): a net trained on these games imitates a search
    that scores its leaves the same way (experiments/2026-11-10-leaf-value, explanation 3)."""
    opts = dict(leaf={"territory": LEAF_TERRITORY, "life": LEAF_LIFE}[leaf], hostile_k=int(hostile[0]),
                hostile_p=float(hostile[1]), rollout=int(rollout))
    if opts == dict(leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0, rollout=0):
        opts = {}                           # all off: the search is called exactly as before the options
    budget = rider_budgets(seed, riders, iterations, budgets, weak)
    weak_rider = budget != iterations
    if not net:
        puct, opponents = 0.0, 0
    weights, crop = (load_net(net)[::-1]) if net else (None, 0)
    if value and not net:
        raise ValueError("--value needs --net: the learned leaf value runs in the search with priors")
    value_net = load_value(value) if value else None
    blind = np.random.default_rng([seed, 0x3A11]).random() < wall_blind_share
    if straight and ladder:
        raise ValueError("--straight and --ladder: one model of the simulated opponents, not two")
    table, straight_kind = None, ""
    if straight:
        if not net:
            raise ValueError("--straight needs --net: the table runs in the search with priors")
        table, straight_kind = read_table(straight), "table"
        if blind:
            table, straight_kind = wall_blind(table), "wall_blind"
    history, ladder_kind = None, ""
    if ladder:
        if not net:
            raise ValueError("--ladder needs --net: the table runs in the search with priors")
        history, ladder_kind = read_ladder(ladder), "table"
        if blind:
            history, ladder_kind = history_table.wall_blind(history), "wall_blind"
    hist = new_history(riders)
    prev = np.zeros(riders, np.int32)       # each rider's last move: 0 straight, 1 turned
    other = other_seats(seed, riders, others)
    agents = {spec: load_agent(spec, others_time) for spec in set(others)}
    board, heads, heading, alive, death = from_game(TronGame(n_riders=riders, size=size, seed=seed))
    obstacles, filled = layout(obstacles, seed, size, heads, obstacle_games)
    board |= filled
    done = np.zeros(1, np.bool_)
    windows = np.zeros((1, riders, CHANNELS, window, window), np.uint8)
    moves = np.zeros(riders, np.int32)
    samples = {k: [] for k in ("window", "visits", "q", "territory", "turn", "rider", "alive_count",
                                  "iterations", "kind")}
    played, isolated = [], []
    turn = 0
    while not nb_over(alive, turn, max_turns):
        nb_batch_windows(board[None], heads[None], heading[None], alive[None], done, windows)
        iso = np.zeros(riders, np.bool_)
        moves[:] = 0
        for i in range(riders):
            if not alive[i]:
                continue
            fill = nb_endgame_move(board, heads, heading, alive, i)
            if other[i]:
                iso[i] = fill >= 0
                moves[i] = _move(agents[other[i]](*observation(board, heads, heading, alive, i)))
                continue
            if fill >= 0:
                moves[i], iso[i] = fill, True
                continue
            b, kind = int(budget[i]), WEAK if weak_rider[i] else FULL
            if caps and not weak_rider[i]:
                opening = alive.sum() >= riders - 2
                share = caps["full"] if np.isscalar(caps["full"]) else caps["full"][0 if opening else 1]
                if np.random.default_rng([seed, turn, i, 0xCA95]).random() < share:
                    b = caps["opening"] if opening else caps["later"]
                else:
                    b, kind = caps["fast"], FAST
            trees = caps.get("trees", 1) if caps and kind == FULL else 1
            v = np.zeros(3, np.int32)
            total = np.zeros(3, np.float64)
            for t in range(trees):
                tree = new_tree(CAPACITY, _tree_seed(seed, turn, i) + 7_919 * t)
                if history is not None:
                    nb_search_net(tree, board, heads, heading, alive, i, b // trees, weights, crop, puct, opponents,
                                  value_net, None, None, history, hist, **opts)
                elif table is not None:
                    nb_search_net(tree, board, heads, heading, alive, i, b // trees, weights, crop, puct, opponents,
                                  value_net, table, prev, **opts)
                elif puct > 0 or opponents > 0:
                    nb_search_net(tree, board, heads, heading, alive, i, b // trees, weights, crop, puct, opponents,
                                  value_net, **opts)
                else:
                    nb_search(tree, board, heads, heading, alive, i, b // trees, **opts)
                child, visits, value = tree[0], tree[1], tree[2]
                for a in range(3):
                    if child[0, a] >= 0:
                        v[a] += visits[child[0, a]]
                        total[a] += value[child[0, a]]
            q = (total / np.maximum(1, v)).astype(np.float32)
            if trees == 1:
                moves[i] = nb_best_move(tree)
            else:                               # the trees' votes: most visits, then the best mean value
                moves[i] = max(range(3), key=lambda a: (v[a], q[a]))
            samples["window"].append(windows[0, i].copy())
            samples["visits"].append(v)
            samples["q"].append(q)
            samples["territory"].append(nb_leaf_value(board, heads, alive, alive, i, int(alive.sum())))
            samples["turn"].append(turn)
            samples["rider"].append(i)
            samples["alive_count"].append(int(alive.sum()))
            samples["iterations"].append(b)
            samples["kind"].append(kind)
        played.append(moves.astype(np.int8))
        isolated.append(iso)
        prev[:] = moves != 0
        for i in np.flatnonzero(alive):
            history_step(hist, i, int(moves[i]))
        turn = nb_step(board, heads, heading, alive, death, turn, moves)
    final = nb_ranks(alive, death)
    out = {k: np.asarray(v) for k, v in samples.items()}
    out["window"] = out["window"].reshape(-1, CHANNELS, window, window).astype(np.uint8)
    out["visits"] = out["visits"].reshape(-1, 3).astype(np.int32)
    out["q"] = out["q"].reshape(-1, 3).astype(np.float32)
    out["territory"] = out["territory"].astype(np.float32)
    for k in ("turn", "rider", "alive_count", "iterations"):
        out[k] = out[k].astype(np.int32)
    out["kind"] = out["kind"].astype(np.int8)
    out["value"] = ((riders - final[out["rider"]]) / (riders - 1)).astype(np.float32)
    out["moves"] = np.asarray(played, np.int8).reshape(-1, riders)
    out["isolated"] = np.asarray(isolated, np.bool_).reshape(-1, riders)
    out["final_ranks"] = final
    out["budgets"] = budget
    out["obstacles"] = filled
    out["obstacle_kind"] = np.str_(obstacles)
    out["net"] = np.str_(net or "")
    out["puct"] = np.float64(puct)
    out["opponents"] = np.int64(opponents)
    out["straight"] = np.str_(straight or "")
    out["straight_kind"] = np.str_(straight_kind)
    out["ladder"] = np.str_(ladder or "")
    out["ladder_kind"] = np.str_(ladder_kind)
    out["others"] = np.asarray(other, dtype=np.str_)
    out["seed"] = np.int64(seed)
    return out


def other_seats(seed, riders, others):
    """Per seat, the agent spec playing it ("" for our search): the specs in `others` on seats drawn by the seed."""
    seats = [""] * riders
    if len(others) > riders:
        raise ValueError(f"{len(others)} other agents for {riders} seats")
    for seat, spec in zip(np.random.default_rng([seed, 0x5EA7]).permutation(riders), others):
        seats[int(seat)] = spec
    return seats


def load_agent(spec, seconds=None):
    """The play() function named "module:function"; with `seconds`, the minimax agents' time a move."""
    import importlib
    module, name = spec.split(":")
    if seconds is not None:
        import agents.mm_paranoid_all.search as minimax
        minimax.TIME_LIMIT = seconds
    return getattr(importlib.import_module(module), name)


def observation(board, heads, heading, alive, i):
    """play()'s arguments for rider i, as tron.engine gives them: the board (0 free, 1 trail), its (row, col,
    direction) and the other living riders'."""
    rider = lambda j: (int(heads[j, 0]), int(heads[j, 1]), DIRECTIONS[int(heading[j])])
    return (board.astype(np.int64), rider(i), [rider(j) for j in np.flatnonzero(alive) if j != i])


def _move(name):
    return MOVES.index(name) if name in MOVES else 0      # anything else: forward, as the engine plays it


def _one(args):
    seed, out, kw = args
    path = Path(out) / f"seed_{seed:06d}.npz"
    if path.exists():                       # resumable: a seed already written is kept
        return seed, 0
    data = play_game(seed, **kw)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)
    return seed, len(data["value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "STOP"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--riders", type=int, default=17)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=800)
    ap.add_argument("--window", type=int, default=31)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--net", help="search with this net's policy as PUCT priors (agents/mcts/weights/*.npz)")
    ap.add_argument("--puct", type=float, default=1.0)
    ap.add_argument("--opponents", type=int, default=0, help="simulated opponents this close move by the net")
    ap.add_argument("--straight", help="the other simulated opponents keep straight on by this table (agents/mcts/train/table.py)")
    ap.add_argument("--ladder", help="the simulated opponents draw from this history table (agents/mcts/train/ladder.py)")
    ap.add_argument("--others", nargs="*", default=[], help="agents (module:function) on seats drawn by the seed")
    ap.add_argument("--others-time", type=float, help="the minimax agents' seconds a move")
    ap.add_argument("--wall-blind-share", type=float, default=0.0, help="with --straight or --ladder: this share of the games plays with the table blind to walls")
    ap.add_argument("--value", help="score the search's leaves by this learned value (agents/mcts/value.py)")
    ap.add_argument("--leaf", choices=("territory", "life"), default="territory", help="the leaf score (MCTS_LEAF)")
    ap.add_argument("--hostile", type=float, nargs=2, metavar=("K", "Q"), default=(0, 0.0),
                    help="the K nearest simulated opponents close on us with probability Q (MCTS_HOSTILE)")
    ap.add_argument("--rollout", type=int, default=0, help="steps played past the tree before a leaf is scored (MCTS_ROLLOUT)")
    ap.add_argument("--budgets", type=int, nargs=2, metavar=("LOW", "HIGH"),
                    help="each rider's iterations drawn log-uniformly from [LOW, HIGH] (default: --iterations)")
    ap.add_argument("--weak", type=int, help="only this many riders (picked by the seed) take --budgets")
    ap.add_argument("--obstacles", default="none", help="cells filled at the start: none, ring, rooms:g:d, walls[:k], trails or mix (agents/mcts/train/obstacles.py)")
    ap.add_argument("--obstacle-games", help="stored games whose real trails `trails` and `mix` start from")
    ap.add_argument("--caps", type=float, nargs=4, metavar=("FULL", "FAST", "OPENING", "LATER"),
                    help="playout caps: share of full searches, fast budget, full budget in the opening and later")
    ap.add_argument("--caps-later-share", type=float, help="with --caps: a different share of full searches after the opening")
    ap.add_argument("--caps-trees", type=int, default=1, help="with --caps: a full search is this many trees, votes combined")
    a = ap.parse_args()
    kw = dict(riders=a.riders, size=a.size, iterations=a.iterations, window=a.window, net=a.net, puct=a.puct,
              opponents=a.opponents, budgets=a.budgets, weak=a.weak, obstacles=a.obstacles,
              obstacle_games=a.obstacle_games, value=a.value, straight=a.straight,
              wall_blind_share=a.wall_blind_share, ladder=a.ladder, others=a.others, others_time=a.others_time,
              leaf=a.leaf, hostile=(int(a.hostile[0]), a.hostile[1]), rollout=a.rollout,
              caps=dict(zip(("full", "fast", "opening", "later"),
                            (a.caps[0] if a.caps_later_share is None else (a.caps[0], a.caps_later_share),
                             *map(int, a.caps[1:]))), trees=a.caps_trees) if a.caps else None)
    generate(range(*a.seeds), a.out, a.workers, **kw)


def generate(seeds, out, workers, **kw):
    """play_game for every seed not yet in `out`, over `workers` processes (1: in this process)."""
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(out), kw) for s in seeds]
    if workers == 1:
        done = map(_one, jobs)
    else:
        # spawn, not fork: the loop trains with torch first, and a worker forked from a process with live
        # OpenMP threads deadlocks at its first Numba parallel call on the OpenMP layer (the desktop's).
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        done = pool.map(_one, jobs)
    for seed, n in done:
        print(f"seed {seed}: {n} samples", flush=True)
    if workers != 1:
        pool.shutdown()


if __name__ == "__main__":
    main()
