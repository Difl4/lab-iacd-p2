"""MCTS by the clock: the search runs in chunks until the budget is spent, then the most visited move.
One tree per core, searched in parallel (root parallelism): the move is the most visited over all trees.
Once nobody else can reach our region, the endgame fill (tron.standard.fill) plays instead.

Not a per-move policy of fixed size, so this play() is written here rather than by make_play.
The twin is chosen at import: the compiled one when Numba imports, the readable one otherwise.
The budget adapts to the machine: the tournament's limit, minus a reserve for the harness's own time
around our call (which we cannot see), minus twice the worst lateness this process has measured (how far
past its deadline play() has returned). The search itself already scales to the CPU: it stops by the
clock, at the slowest rate seen. Read at every call: MCTS_BUDGET_S pins a fixed budget (evaluations),
MCTS_ITERATIONS pins the iterations per move and tree
instead (evaluations on a loaded machine, self-play), MCTS_THREADS the number of trees (default: the cores), MCTS_SYNC=1 pools the trees' root statistics at every checkpoint, MCTS_RESERVE_S sets the reserve, MCTS_ENDGAME=0 turns the fill off and MCTS_REUSE=1 the tree reuse on (ablations).
MCTS_LEAF=life evaluates the leaves by expected lifetime (standard.life_value) instead of territory; a learned
value (MCTS_VALUE) takes its place when both are set.
MCTS_HOSTILE=k:q makes the k opponents nearest to us by free cells close on our head with probability q at every
simulated step (standard.hostile_moves; "q" alone: k = 1). MCTS_ROLLOUT=d plays a line that leaves the tree d more
steps before scoring it (standard.rollout_move). Both off by default (experiments/2026-11-17-kept-space).
A setting can differ per seat, to seat variants in one game: play_b reads MCTS_<NAME>_B before MCTS_<NAME>
(play_c _C, play_d _D, play_e _E), for LEAF, HOSTILE, ROLLOUT and PUCT as MCTS_NET_B already does for the net.
MCTS_NET names a policy net (agents.mcts.train.train.export) whose move probabilities lead the search
as PUCT priors, with MCTS_PUCT its constant; unset, play() uses DEFAULT_NET, and set empty the search is
plain UCB1. With a net, MCTS_OPPONENTS=r makes the simulated opponents within r cells move by it too
(DEFAULT_OPPONENTS with the default net, 0 otherwise: nobody), and MCTS_OPPONENTS=-k the k nearest ones that
can reach us, by steps through free cells, however far (each entry its own when set: MCTS_OPPONENTS_B, ...).
MCTS_STRAIGHT makes the opponents the net does not move keep straight on when they can: a probability p, or a
table file (weights/straight_*.json: P(straight) by the rider's previous move, its free moves and the wall ahead,
experiments/2026-11-12-opponent-model; each rider's previous move is read from where the heads were at the last
call). MCTS_COUNT=s moves that table for each opponent by what it is seen to do during the game, the table
counting as s decisions (standard.rider_tables; each entry its own: MCTS_COUNT_B, ...; play() with its defaults:
DEFAULT_COUNT). MCTS_CARRY=w starts every opponent of a later game with w decisions at the rates seen in this
process's earlier games; MCTS_PREV=0 forgets the opponents' previous move at the root (an ablation). Unset, play() with its default net uses DEFAULT_STRAIGHT; set empty, or unset for any other entry or net: any
free move alike. Each entry its own: MCTS_STRAIGHT_B, ...; it needs a net.
MCTS_LADDER names a history table file (agents.mcts.train.ladder: an .npz holding `table`, or an .npy; standard.LADDER_SHAPE): the opponents
the net does not move then draw left, straight or right by their legal moves, the wall ahead and their own recent
moves (run length, the sides of their last two turns, the run before; experiments/2026-11-13-opponent-history),
each opponent's history followed from call to call (root_history); it replaces MCTS_STRAIGHT and its counting.
Each entry its own: MCTS_LADDER_B, ...; it needs a net. MCTS_LADDER_COUNT=b moves that table for each opponent by
what it is seen to do in this game: its straights, turns to the side of its last turn and the other turns, each against
what the table expected of it, with b decisions of the table as the prior (ladder_shift; experiments/2026-11-13-
opponent-history/counting.py). Each entry its own: MCTS_LADDER_COUNT_B, ...
MCTS_ROOT_CUT=f lowers by f the root priors of moves that cut our reachable space below half the best move's
(agents.mcts.value.root_cut_priors; each entry its own: MCTS_ROOT_CUT_B, ...); it needs a net.
MCTS_VALUE names a learned leaf value (agents.mcts.value, a weights file in weights/) that scores the search's leaves
instead of the territory score; each entry reads its own (play_b: MCTS_VALUE_B, ...). It needs Numba and a net.

Tree reuse (as PopOut's), off unless MCTS_REUSE=1 (with random opponents it did not help; see the README): after a search the tree is kept, and on the next call, if the position continues
the last one (our head where the chosen move put it, the board only grown), the played move's subtree
becomes the new root. Anything else (a new game, a module reloaded between moves) starts a fresh tree.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from submission.tron.encoding import DC, DR, TURN, from_protocol, move_name
from submission.tron.engine import MOVE_LIMIT_S

try:
    from submission.agents.mcts.optimized import clear_forest, new_forest
    from submission.agents.mcts.optimized import nb_endgame_move as endgame_move
    from submission.agents.mcts.optimized import nb_forest_best_move as best_move
    from submission.agents.mcts.optimized import nb_forest_reroot as reroot
    from submission.agents.mcts.optimized import nb_forest_search as search
    from submission.agents.mcts.optimized import nb_forest_search_net as search_net
    from submission.agents.mcts.optimized import nb_leaf_value as leaf_value
    from submission.agents.mcts.optimized import nb_life_value as life_value
    from submission.agents.mcts.optimized import nb_policy as policy
    from submission.agents.mcts.optimized import nb_sync_roots as sync_roots
    from submission.agents.mcts.optimized import merge_scratch, nb_merge_forest as merge_forest
    from submission.agents.mcts.optimized import nb_shared_search_net as shared_search_net, tree_seed
    from submission.tron.optimized.fill import nb_isolated as isolated
    from submission.agents.mcts.value import learned_value
except ModuleNotFoundError as e:
    if e.name != "numba":
        raise
    from submission.agents.mcts.standard import clear_forest, endgame_move, leaf_value, life_value, new_forest, policy
    from submission.agents.mcts.standard import forest_best_move as best_move
    from submission.agents.mcts.standard import forest_reroot as reroot
    from submission.agents.mcts.standard import forest_search as search
    from submission.agents.mcts.standard import forest_search_net as search_net
    from submission.agents.mcts.standard import sync_roots
    from submission.tron.standard.fill import isolated
    learned_value = None                          # the learned leaf value is Numba only (MCTS_VALUE)
    merge_scratch = merge_forest = None           # so is the merge (MCTS_MERGE)
    shared_search_net = tree_seed = None          # and the shared tree (MCTS_SHARED)
from submission.agents.mcts.standard import (LADDER_SHAPE, LEAF_LIFE, LEAF_TERRITORY, history_step, ladder_probs, load_net,
                                  new_history, read_ladder, read_table, rider_tables, straight_table, wall_ahead,
                                  wall_bucket)

CAPACITY = 1 << 17       # nodes per tree; one per iteration, so far above what a move's budget reaches
MIN_ITERATIONS = 3       # every root move tried once before the clock may stop the search
FRACTION = 4             # a chunk is sized to take 1/FRACTION of the time left at the slowest rate seen, so
                         # chunks shrink toward the deadline: each launch of the parallel search costs
                         # ~0.4 ms (TBB), so fixed chunks of 16 cost 19% of the iterations; and chunks sized
                         # by the average rate once overshot a 0.9 s budget by up to 132 ms on 128²


SYNC_CHECKPOINTS = 16    # with MCTS_SYNC=1 and pinned iterations: the search in this many parts, synced between

LIMIT_S = MOVE_LIMIT_S   # the tournament's move limit (tron.engine)
MIN_BUDGET_S = 0.05

_reuse = {"tree": None, "expect": None}   # the last search's forest, and where its move puts our head
_forest = {"trees": None}                 # allocated once per tree count, cleared between moves
_late = {"worst": 0.0}    # the worst lateness measured in this process, seconds (negative: early)


def reserve():
    """Seconds kept for what the clock inside play() cannot see: from our last clock read to the engine
    reading its own. Everything else is measured on the machine, as lateness. 50 ms: on the organiser's clock
    (9 Nov, 6 teams) a 20 ms reserve left 18.7 ms; a 17-team machine is the unknown, and 30 ms more costs 3% of
    the iterations."""
    return float(os.environ.get("MCTS_RESERVE_S", "0.05"))


def budget():
    pinned = os.environ.get("MCTS_BUDGET_S")
    if pinned:
        return float(pinned)
    return max(MIN_BUDGET_S, LIMIT_S - reserve() - 2 * max(0.0, _late["worst"]))


def seat_of(net_variable):
    """The seat an entry's net variable names: "" for MCTS_NET (play), "B" for MCTS_NET_B (play_b), ..."""
    return net_variable[len("MCTS_NET_"):] if net_variable.startswith("MCTS_NET_") else ""


def setting(name, seat=""):
    """MCTS_<name>_<seat> when this seat has its own value (play_b is seat "B"), else MCTS_<name>; None if unset."""
    if seat:
        own = os.environ.get(f"MCTS_{name}_{seat}")
        if own is not None:
            return own
    return os.environ.get(f"MCTS_{name}")


LEAVES = {"territory": LEAF_TERRITORY, "life": LEAF_LIFE}


def leaf(seat=""):
    """The leaf evaluation this seat searches with: MCTS_LEAF (territory by default, or life)."""
    return LEAVES[setting("LEAF", seat) or "territory"]


def hostile(seat=""):
    """(k, q) from this seat's MCTS_HOSTILE ("k:q", or "q" for k = 1); (0, 0.0) unset: nobody hostile."""
    value = setting("HOSTILE", seat)
    if not value:
        return 0, 0.0
    k, _, q = value.rpartition(":")
    return int(k or 1), float(q)


def rollout(seat=""):
    """The steps this seat's MCTS_ROLLOUT plays past the tree before a leaf is scored; 0 unset."""
    value = setting("ROLLOUT", seat)
    return int(value) if value else 0


def knobs(seat=""):
    """The search's leaf, hostile and rollout arguments for this seat, always all four and always of the same types:
    Numba compiles one variant per set of arguments given, and _warm_up compiles this one (KNOBS_OFF)."""
    k, q = hostile(seat)
    return dict(leaf=leaf(seat), hostile_k=int(k), hostile_p=float(q), rollout=int(rollout(seat)))


KNOBS_OFF = dict(leaf=LEAF_TERRITORY, hostile_k=0, hostile_p=0.0, rollout=0)


def endgame_on():
    return os.environ.get("MCTS_ENDGAME", "1") != "0"


def pinned_iterations(b=None, heads=None, alive=None):
    """MCTS_ITERATIONS per tree, or with MCTS_BUDGET_MODEL the model's draw for this position (budget_draw)."""
    value = os.environ.get("MCTS_ITERATIONS")
    if value:
        return int(value)
    if b is not None and budget_model() is not None:
        return budget_draw(b, heads, None, alive)
    return 0


_budget_models = {}


def budget_model():
    """MCTS_BUDGET_MODEL: a JSON of the tournament's iterations per tree (experiments/2026-11-20-root-prior/
    measure_budget.py): log iterations piecewise linear in the filled fraction (fill_knots, log_iters) plus
    alive_coef x riders alive, a normal spread sd in log space, times scale (the machine's speed)."""
    path = os.environ.get("MCTS_BUDGET_MODEL")
    if not path:
        return None
    if path not in _budget_models:
        _budget_models[path] = json.loads(Path(path).read_text())
    return _budget_models[path]


def budget_draw(b, heads, heading, alive):
    """The pinned budget of this position: the spread's draw is keyed by the board (filled cells and the set of
    heads), so every seat of a turn gets the same budget and the arms stay paired."""
    m = budget_model()
    filled = int(np.count_nonzero(b))
    mu = float(np.interp(filled / b.size, m["fill_knots"], m["log_iters"])) + m["alive_coef"] * int(alive.sum())
    key = filled * 1_000_003 + int((heads[:, 0].astype(np.int64) * b.shape[1] + heads[:, 1]).sum())
    z = np.random.default_rng(key).standard_normal()
    return max(MIN_ITERATIONS, int(round(m.get("scale", 1.0) * np.exp(mu + m["sd"] * z))))


def threads():
    """Trees searched in parallel, one per core: the tournament gives each agent the machine's cores."""
    value = os.environ.get("MCTS_THREADS")
    return int(value) if value else (os.process_cpu_count() or 1)


def shared_on():
    """MCTS_SHARED=1: one tree that threads() workers search at once (optimized.nb_shared_search_net; 21 Nov, Tiago:
    the depth of one tree with every core's iterations) instead of a tree per core; each worker does the iterations a
    tree would, so the budget per core is unchanged."""
    return os.environ.get("MCTS_SHARED", "0") == "1"


_shared = {"rngs": None}


def _fresh_forest(seed, shared=None):
    """shared: this seat's choice (None: shared_on()). A forest per shape is kept, so seats of both kinds in one
    process allocate once each; _forest["trees"] is the last one handed out."""
    shared = shared_on() if shared is None else shared
    trees, capacity = (1, CAPACITY * threads()) if shared else (threads(), CAPACITY)
    kept = _forest.setdefault("shapes", {})
    forest = kept.get((trees, capacity))
    if forest is None:
        forest = kept[(trees, capacity)] = new_forest(trees, capacity, seed)
    else:
        clear_forest(forest, seed)
    _forest["trees"] = forest
    if shared:
        workers = threads()
        _shared["rngs"] = np.array([[tree_seed(seed, w)] for w in range(workers)], np.uint64)
    return forest


def sync_on():
    return os.environ.get("MCTS_SYNC", "0") == "1"


def merge_parts():
    """MCTS_MERGE=K (pinned iterations): the search in K parts, the trees merged into one after each
    (optimized.nb_merge_forest; 21 Nov, Tiago: deeper trees than root parallelism). 0 or 1: off."""
    value = os.environ.get("MCTS_MERGE")
    return int(value) if value else 0


def merge_scaled():
    """MCTS_MERGE_SCALED=1: each tree continues from its 1/trees share of the merge (optimized.nb_merge_forest)."""
    return os.environ.get("MCTS_MERGE_SCALED", "0") == "1"


_merge = {}


def _merge_scratch():
    if _merge.get("capacity") != CAPACITY:
        _merge.update(capacity=CAPACITY, scratch=merge_scratch(CAPACITY))
    return _merge["scratch"]


def reuse_on():
    return os.environ.get("MCTS_REUSE", "0") == "1"


_nets = {}


DEFAULT_NET = ("weights", "net1.npz")   # first in experiments/ranking, full games (2026-11-08), next to this file
DEFAULT_OPPONENTS = 0                   # nobody: every opponent by DEFAULT_STRAIGHT, as measured (2026-11-12)
DEFAULT_COUNT = 20.0                    # MCTS_COUNT for play() with its default net and table
DEFAULT_STRAIGHT = ("weights", "straight_staff_open.json")   # the other teams' riders, 9-12 Nov, before they are sealed off


def net(variable="MCTS_NET", seat=None):
    """(weights, crop, puct, opponent radius) of the net named in `variable`, loaded once per path; None: no net.
    play()'s own variable, unset, means DEFAULT_NET with opponents DEFAULT_OPPONENTS; set empty, no net."""
    if seat is None:
        seat = seat_of(variable)
    path = os.environ.get(variable)
    default = path is None and variable == "MCTS_NET"
    if default:
        path = str(Path(__file__).parent.joinpath(*DEFAULT_NET))
    if not path:
        return None
    if path not in _nets:
        crop, weights = load_net(path)
        _nets[path] = (weights, crop)
    radius = os.environ.get(variable.replace("MCTS_NET", "MCTS_OPPONENTS"),
                            os.environ.get("MCTS_OPPONENTS", str(DEFAULT_OPPONENTS) if default else "0"))
    return (*_nets[path], float(setting("PUCT", seat) or "1.0"), int(radius))


_tables = {}


def straight(net_variable="MCTS_NET"):
    """The entry's MCTS_STRAIGHT table (MCTS_NET_B -> MCTS_STRAIGHT_B): a (2, 2, 5) P(straight) array, constant
    for a number, read once from a table file (its "table" maps "prev,free moves,wall bucket" to P); None unset
    or empty. play()'s own, unset with the default net, is DEFAULT_STRAIGHT."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_STRAIGHT"))
    if value is None and net_variable == "MCTS_NET" and os.environ.get("MCTS_NET") is None:
        value = str(Path(__file__).parent.joinpath(*DEFAULT_STRAIGHT))
    if not value:
        return None
    try:
        return straight_table(float(value))
    except ValueError:
        pass
    if value not in _tables:
        _tables[value] = read_table(value)
    return _tables[value]


_ladders = {}


def ladder(net_variable="MCTS_NET"):
    """The entry's MCTS_LADDER table (MCTS_NET_B -> MCTS_LADDER_B), read once per path; None unset or empty."""
    path = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_LADDER"))
    if not path:
        return None
    if path not in _ladders:
        _ladders[path] = read_ladder(path)
    return _ladders[path]


def ladder_count(net_variable="MCTS_NET"):
    """The entry's MCTS_LADDER_COUNT (MCTS_NET_B -> MCTS_LADDER_COUNT_B): the prior's weight in decisions; None unset
    or empty: the history table alike for all."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_LADDER_COUNT"))
    return float(value) if value else None


def count(net_variable="MCTS_NET"):
    """The entry's MCTS_COUNT (MCTS_NET_B -> MCTS_COUNT_B): how many decisions the table is worth against what
    each opponent is seen to do in this game (standard.rider_tables); None unset or empty: the table for all.
    play()'s own, unset with the default net and table, is DEFAULT_COUNT."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_COUNT"))
    if value is None and net_variable == "MCTS_NET" and all(os.environ.get(k) is None for k in ("MCTS_NET", "MCTS_STRAIGHT")):
        return DEFAULT_COUNT
    return float(value) if value else None


def carry(net_variable="MCTS_NET"):
    """The entry's MCTS_CARRY (MCTS_NET_B -> MCTS_CARRY_B): how many decisions each opponent starts a game with, at
    the rates the entry's riders saw in this process's earlier games (all opponents pooled: seats change between
    games). None unset or empty, and nothing in a first game. It needs MCTS_COUNT."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_CARRY"))
    return float(value) if value else None


def prev_known(net_variable="MCTS_NET"):
    """False with the entry's MCTS_PREV=0 (MCTS_NET_B -> MCTS_PREV_B): every opponent is taken to have gone straight
    before the root, as the search of 12 Nov's paired games did (an ablation)."""
    return os.environ.get(net_variable.replace("MCTS_NET", "MCTS_PREV"), "1") != "0"


_games = {"seen": 0}     # games this process has been asked to play: first calls, the board holding only heads
PROBE_STEP_S = 0.1       # see _probe
PROBE_CAP_S = 0.3


def _probe(start):
    """Does the tournament keep one process for all the games of a run? Nothing we are given says, and what we
    learn about the opponents in one game is only worth carrying to the next if it does (MCTS_CARRY). So, for a
    weekly run: once sealed off, where a move costs about a millisecond and nothing can change our rank, each move
    takes PROBE_STEP_S longer per game this process has already seen (at most PROBE_CAP_S). The staff publish every
    team's mean move time per game: ours on the sealed moves then reads 1 ms in every game if each game is a new
    process, and about 1, 100, 200, 300 ms over a run's four games if the process lives on. Answered: 100 ms in
    game 1 and 300 ms in games 2-4 in every run of 16-21 Nov, so one process plays all four; off unless MCTS_PROBE=1
    (each sealed-off move cost the staff's run 0.3 s)."""
    wait = min(PROBE_STEP_S * (_games["seen"] - 1), PROBE_CAP_S) - (time.perf_counter() - start)
    if wait > 0 and os.environ.get("MCTS_PROBE", "0") == "1":
        time.sleep(wait)


_field = {}      # per entry: what its riders saw of all opponents in the games before (seen's cells, summed)


_seats = {}      # per rider of ours in this process, by the cell its head was in at its last search: what it saw then
MAX_SEATS = 64   # riders of ours that died leave theirs behind: emptied at this many (and at every new game)


def root_prev(heads, heading, last_heads, last_heading, n):
    """Each rider's move before this position and which rider of the last call it is: the one whose head was in
    the cell behind it then; it turned (1) when its heading is no longer that one's, else it went straight (0).
    (0, -1) when nothing is known (a first call). What opponent_moves_net's table conditions on at the root."""
    prev, source = np.zeros(len(heads), np.int32), np.full(len(heads), -1, np.int64)
    if last_heads is None:
        return prev, source
    was = {(int(r), int(c)): j for j, (r, c) in enumerate(last_heads)}
    for i in range(len(heads)):
        h = int(heading[i])
        j = was.get(((int(heads[i, 0]) - int(DR[h])) % n, (int(heads[i, 1]) - int(DC[h])) % n), -1)
        if j >= 0:
            source[i] = j
            prev[i] = int(last_heading[j]) != h
    return prev, source


def root_history(heads, heading, last, n):
    """Each rider's history (standard.new_history) at this call: the rider of the last call found by root_prev's
    matching, stepped by the move it made since (its heading turned left, right or not); a rider not found, and
    every rider at a first call, starts with none."""
    hist = new_history(len(heads))
    if last is None or last.get("hist") is None:
        return hist
    _, source = root_prev(heads, heading, last["heads"], last["heading"], n)
    for i in range(len(heads)):
        j = int(source[i])
        if j < 0:
            continue
        hist[i] = last["hist"][j]
        d = (int(heading[i]) - int(last["heading"][j])) % 4
        history_step(hist, i, 0 if d == 0 else 1 if d == int(TURN[1]) % 4 else 2)
    return hist


def history_model(b, heads, heading, entry="MCTS_NET"):
    """(every rider's history for this search (root_history), each rider's shift on the table (ladder_shift) or None
    without MCTS_LADDER_COUNT), and the seat's memory brought up to this call."""
    last = _seat(b, heads, heading)
    hist = root_history(heads, heading, last, b.shape[0])
    prior = ladder_count(entry)
    obs = exp = shift = None
    if prior is not None:
        if last is not None and last.get("obs") is not None:
            obs, exp = ladder_counts(last, heads, heading, ladder(entry))
        else:
            obs, exp = np.zeros((len(heads), 3)), np.zeros((len(heads), 3))
        shift = ladder_shift(obs, exp, prior)
    _seats[(int(heads[0, 0]), int(heads[0, 1]))] = dict(
        board=b.copy() if prior is not None else None, heads=heads.copy(), heading=heading.copy(),
        prev=np.zeros(len(heads), np.int32), seen=None, total=np.zeros((2, 3)), trails=int(np.count_nonzero(b)),
        entry=entry, hist=hist, obs=obs, exp=exp)
    return hist, shift


def ladder_counts(last, heads, heading, table):
    """(obs, exp) for this call's riders, each (riders, 3) over the table's moves in its frame (straight, the side
    of the last turn, the other side): the last call's, each rider's carried over by root_prev's matching, plus the
    decision it took since when it had one (two free moves or more on the last board, not yet alone in its region:
    the habits of a sealed rider differ): obs the move it made, exp the table's distribution there."""
    board, was_heads, was_heading, was_hist = last["board"], last["heads"], last["heading"], last["hist"]
    n = board.shape[0]
    _, source = root_prev(heads, heading, was_heads, was_heading, n)
    everyone = np.ones(len(was_heads), np.bool_)
    obs, exp = np.zeros((len(heads), 3)), np.zeros((len(heads), 3))
    for i in range(1, len(heads)):
        j = int(source[i])
        if j < 0:
            continue
        obs[i], exp[i] = last["obs"][j], last["exp"][j]
        found = ladder_probs(board, was_heads, was_heading, j, was_hist, table)
        if found is None or isolated(board, was_heads, everyone, j):
            continue
        mask, mirrored, p = found
        order = (0, 2, 1) if mirrored else (0, 1, 2)
        legal = np.array([mask >> order[k] & 1 for k in range(3)], bool)
        q = np.where(legal, p, 0.0)
        d = (int(heading[i]) - int(was_heading[j])) % 4
        move = 0 if d == 0 else 1 if d == int(TURN[1]) % 4 else 2
        obs[i, order.index(move)] += 1
        exp[i] += q / q.sum()
    return obs, exp


def ladder_shift(obs, exp, prior):
    """Each rider's factors on the table's three moves: (seen + prior) / (expected + prior), so a rider seen to go
    straight more often than the table expects is drawn straight more often in the search (ladder_move)."""
    return np.ascontiguousarray((obs + prior) / (exp + prior), np.float64)


def observed(last, source, heading, table):
    """seen (standard.rider_tables) for this call's riders, and the game's total over all opponents: the last
    call's, each rider's carried over by `source`, plus the decision it took since, when it had one: forward and a turn free on the last board, and not yet
    alone in its region (a sealed rider fills, another habit: experiments/2026-11-12-opponent-model)."""
    board, heads, was_heading = last["board"], last["heads"], last["heading"]
    n = board.shape[0]
    everyone = np.ones(len(heads), np.bool_)
    seen, total = np.zeros((len(source), 2, 3)), last["total"].copy()
    for i in range(1, len(source)):
        j = int(source[i])
        if j < 0:
            continue
        seen[i] = last["seen"][j]
        r, c, h = int(heads[j, 0]), int(heads[j, 1]), int(was_heading[j])
        free = [board[(r + int(DR[(h + int(TURN[m])) % 4])) % n, (c + int(DC[(h + int(TURN[m])) % 4])) % n] == 0
                for m in range(3)]
        if not free[0] or sum(free) < 2 or isolated(board, heads, everyone, j):
            continue
        before = int(last["prev"][j])
        decision = (1, int(heading[i]) == h, table[before, sum(free) - 2, wall_bucket(wall_ahead(board, r, c, h))])
        seen[i, before] += decision
        total[before] += decision
    return seen, total


def _seat(b, heads, heading):
    """What this rider of ours stored at its last search (None: a first call, a new game, a call missed), taken
    out of _seats: found by the cell behind our head, where it stood then, on a board with fewer trails."""
    trails = int(np.count_nonzero(b))
    if trails <= len(heads) or len(_seats) >= MAX_SEATS:      # only the heads: a game begins, the last one's go
        for key in [k for k, v in _seats.items() if v["trails"] > trails or len(_seats) >= MAX_SEATS]:
            gone = _seats.pop(key)
            if gone["seen"] is not None:
                _field[gone["entry"]] = _field.get(gone["entry"], 0) + gone["total"]
    n, h = b.shape[0], int(heading[0])
    last = _seats.pop(((int(heads[0, 0]) - int(DR[h])) % n, (int(heads[0, 1]) - int(DC[h])) % n), None)
    return last if last is not None and last["trails"] < trails else None


def opponents_model(b, heads, heading, table, strength, entry="MCTS_NET", carried=None, known=True):
    """(table, prev) for this search and the seat's memory brought up to this call: each rider's previous move
    (all straight unless `known`), and, with a `strength` (MCTS_COUNT), the table moved for each opponent by its
    decisions seen so far; with `carried` (MCTS_CARRY) a game starts from the entry's earlier games."""
    last = _seat(b, heads, heading)
    if last is None:
        prev, source = root_prev(heads, heading, None, None, b.shape[0])
    else:
        prev, source = root_prev(heads, heading, last["heads"], last["heading"], b.shape[0])
    if not known:
        prev[:] = 0
    seen, total = None, np.zeros((2, 3))
    if strength is not None and (last is None or last["seen"] is None):
        seen = np.zeros((len(heads), 2, 3))
        before = _field.get(entry)
        if carried and before is not None:
            seen[1:] = before * (carried / np.maximum(before[:, :1], 1.0))   # `carried` decisions at those rates
    elif strength is not None:
        seen, total = observed(last, source, heading, table)
    _seats[(int(heads[0, 0]), int(heads[0, 1]))] = dict(
        board=b.copy() if seen is not None else None, heads=heads.copy(), heading=heading.copy(), prev=prev,
        seen=seen, total=total, trails=int(np.count_nonzero(b)), entry=entry)
    return (table if seen is None else rider_tables(table, seen, strength)), prev


_values = {}


CUT_RATIO = 0.5          # a move cuts our space when it leaves fewer cells than this share of the best move's


def root_cut(net_variable):
    """The entry's MCTS_ROOT_CUT factor (MCTS_NET_B -> MCTS_ROOT_CUT_B), or None."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_ROOT_CUT"))
    return float(value) if value else None


def value_net(net_variable):
    """The learned leaf value named in the entry's MCTS_VALUE variable (MCTS_NET_B -> MCTS_VALUE_B), loaded once
    per path; None: the territory score."""
    path = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_VALUE"))
    if not path:
        return None
    if learned_value is None:
        raise RuntimeError("MCTS_VALUE needs Numba: agents.mcts.value has no readable twin")
    if path not in _values:
        from submission.agents.mcts.value import load_value
        _values[path] = load_value(path)
    return _values[path]


def _search(tree, b, heads, heading, alive, iterations, with_net, with_value=None, how_straight=None, prev=None,
            how_history=None, hist=None, shift=None, options=None, with_student=None, fovea=None, shared=None):
    """One call of the search with this entry's options. The value, the straight table and the history table are
    passed only when on, the options (knobs) always: Numba compiles a variant per set of arguments given, and
    _warm_up compiles these, so the two leaves share one and a seat on the life leaf compiles nothing in a game."""
    options = KNOBS_OFF if options is None else options
    if with_net is None:
        search(tree, b, heads, heading, alive, 0, iterations, options["leaf"], options["hostile_k"],
               options["hostile_p"], options["rollout"])
        return
    extra = {}
    if with_value is not None:
        extra["value_net"] = with_value
    if how_history is not None:
        extra["ladder"], extra["hist"] = how_history, hist
        if shift is not None:
            extra["shift"] = shift
    elif how_straight is not None:
        extra["straight"], extra["prev"] = how_straight, prev
    if with_student is not None:
        extra["student"] = with_student                 # agents.mcts.student (experiments/2026-11-17-student)
    if fovea is not None:
        extra["fovea"] = fovea                          # the foveated MLP's priors at every node (fovea_root)
    if (shared_on() if shared is None else shared):
        shared_search_net(tuple(x[0] for x in tree), _shared["rngs"], b, heads, heading, alive, 0,
                          iterations, *with_net, **options, **extra)
        return
    search_net(tree, b, heads, heading, alive, 0, iterations, *with_net, **options, **extra)


def _continued_tree(b, heads, heading):
    """The last tree re-rooted on the move played, when this call continues the last one; else None."""
    tree, expect = _reuse["tree"], _reuse["expect"]
    _reuse["tree"] = None
    if tree is None or not reuse_on():
        return None
    r, c, h, trails, move = expect
    if heads[0, 0] != r or heads[0, 1] != c or heading[0] != h or int(b.sum()) <= trails:
        return None
    reroot(tree, move)
    return tree


def _remember(tree, b, heads, heading, move):
    n = b.shape[0]
    h = (int(heading[0]) + int(TURN[move])) % 4
    _reuse["tree"] = tree
    _reuse["expect"] = ((int(heads[0, 0]) + int(DR[h])) % n, (int(heads[0, 1]) + int(DC[h])) % n, h,
                        int(b.sum()), move)


def warm(with_net):
    """Compile (or load the cache for) the search with priors, or the plain one, before anything times it."""
    b = np.zeros((8, 8), np.uint8)
    heads = np.array([[1, 1], [5, 5]], np.int32)
    heading, alive = np.zeros(2, np.int8), np.ones(2, np.bool_)
    tree = new_forest(2, 8, 1)
    if with_net:                   # the arguments exactly as _search passes them, or Numba compiles again
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, **KNOBS_OFF)
    else:
        search(tree, b, heads, heading, alive, 0, 4, *KNOBS_OFF.values())
    return tree, b, heads, heading, alive


def warm_shared():
    """The shared search's variants compiled (plain and with the opponent table, as _search passes them) and its
    tree allocated, for a seat that searches one tree (MCTS_SHARED, or _play(shared=True))."""
    tree, b, heads, heading, alive = warm(True)
    view = tuple(x[0] for x in new_forest(1, 64, 0))
    rngs = np.ones((2, 1), np.uint64)
    shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, **KNOBS_OFF)
    shared_search_net(view, rngs, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1,
                      straight=straight_table(0.5), prev=np.zeros(2, np.int32), **KNOBS_OFF)
    _fresh_forest(0, True)


def _warm_up():
    """Compile (or load the cache) now, at import, never inside play(): everything the agent as configured can
    call during a game. The other search variant and the alone policy (no opponent alive, so the game is over)
    are left out, which halves a cold first import; warm() compiles a variant when an experiment switches."""
    tree, b, heads, heading, alive = warm(net() is not None)
    if any(k.startswith("MCTS_ROOT_CUT") and v for k, v in os.environ.items()):
        from submission.agents.mcts.value import root_cut_priors
        root_cut_priors(b, heads, heading, alive, 0, np.ones(3, np.float32), CUT_RATIO, 0.5)
        from submission.agents.mcts.optimized import nb_net_input, nb_net_policy
        nb_net_policy(_no_weights(), nb_net_input(b, heads, heading, alive, 0, 1))   # the root's own prior
    if straight() is not None or any(k.startswith("MCTS_STRAIGHT") and v for k, v in os.environ.items()):
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, straight=straight_table(0.5),
                   prev=np.zeros(2, np.int32), **KNOBS_OFF)
    if any(k.startswith("MCTS_LADDER") and v for k, v in os.environ.items()):
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, ladder=np.zeros(LADDER_SHAPE),
                   hist=new_history(2), **KNOBS_OFF)
    if any(k.startswith("MCTS_LADDER_COUNT") and v for k, v in os.environ.items()):
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, ladder=np.zeros(LADDER_SHAPE),
                   hist=new_history(2), shift=np.ones((2, 3)), **KNOBS_OFF)
        isolated(b, heads, alive, 1)                         # ladder_counts asks it of every opponent, from Python
    if count() is not None or any(k.startswith("MCTS_COUNT") and v for k, v in os.environ.items()):
        isolated(b, heads, alive, 1)                         # observed() asks it of every opponent, from Python
    if any(k.startswith("MCTS_VALUE") and v for k, v in os.environ.items()):
        from submission.agents.mcts.value import no_value
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, no_value(), **KNOBS_OFF)
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, no_value(),   # with the table
                   straight_table(0.5), np.zeros(2, np.int32), **KNOBS_OFF)
        learned_value(b, heads, alive, 0, 2, no_value())     # play() times one leaf with it before searching
    best_move(tree)
    reroot(tree, int(best_move(tree)))
    sync_roots(tree)
    clear_forest(tree, 2)
    _forest["trees"] = _forest.setdefault("shapes", {})[(threads(), CAPACITY)] = new_forest(threads(), CAPACITY, 0)
    if shared_on():
        warm_shared()
    endgame_move(b, heads, heading, alive, 0)
    leaf_value(b, heads, alive, alive, 0, 2)
    life_value(b, heads, alive, alive, 0, 2)                 # play() times one leaf with it on MCTS_LEAF=life


def _no_weights():
    """A net of the shapes load_net returns, to compile the search with priors at import."""
    one, two = np.zeros(1, np.float32), np.zeros((1, 1), np.float32)
    return (np.zeros((3 * 1 * 1 + 1, 1), np.float32), one, two, one, np.zeros((1, 3), np.float32),
            np.zeros(3, np.float32), two, one)


def play(board, position, opponent_heads):
    return _play(board, position, opponent_heads, "MCTS_NET")


def play_b(board, position, opponent_heads):
    """play() searching with the net named in MCTS_NET_B: two nets seated in one game."""
    return _play(board, position, opponent_heads, "MCTS_NET_B")


def play_c(board, position, opponent_heads):
    """play() with the net in MCTS_NET_C: a third net in the same game (a tournament of generations)."""
    return _play(board, position, opponent_heads, "MCTS_NET_C")


def play_e(board, position, opponent_heads):
    """play() with the net in MCTS_NET_E, a fifth."""
    return _play(board, position, opponent_heads, "MCTS_NET_E")


def play_d(board, position, opponent_heads):
    """play() with the net in MCTS_NET_D, a fourth; left unset, the search runs without a net."""
    return _play(board, position, opponent_heads, "MCTS_NET_D")


def _play(board, position, opponent_heads, net_variable, student=None, root_prior=None, node_prior=None, shared=None,
          weights=None, steer=None, started=None):
    """student: an object with observe(b, heads, heading) (every call), root(b, heads, heading, alive) (the search's
    student tuple, or None for the usual leaf) and charge (seconds taken off the budget: its own work outside the
    search; experiments/2026-11-17-student/agent.py). root_prior: (fovea_root weights (fovea_root.load), strength k):
    the fresh root's priors become the net's and the foveated MLP's blended, fovea_root.blend (k 0: the net's, 1: the
    MLP's, > 1: the MLP's sharpened; experiments/2026-11-20-root-prior). node_prior: fovea_root weights whose MLP gives
    our priors at every node of the search instead of the net (optimized.nb_fovea_prior; the root's included). shared:
    this seat's tree is one tree for every worker (True) or a forest (False); None follows MCTS_SHARED (shared_on).
    weights: a net file (load_net) whose weights and crop replace the entry's net's everywhere it is used, its puct,
    opponent radius and every other setting of the entry kept (a candidate net in one seat). steer: forecast maps
    (agents.mcts.exploit) the simulated opponents lean to (optimized.nb_opponent_moves_net), or a function of (table,
    prev, b, heads, heading) returning them, called with this search's opponent table; needs the straight table.
    started: the perf_counter() at which the caller's move began, when it worked before this call (the budget counts
    from there)."""
    start = time.perf_counter() if started is None else started
    deadline = start + budget() - (student.charge if student is not None else 0.0)
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    if int(np.count_nonzero(b)) <= len(heads):
        _games["seen"] += 1
    if student is not None:
        student.observe(b, heads, heading)
    if not opponent_heads:
        _reuse["tree"] = None
        return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))   # alone: the first free move
    end = int(endgame_move(b, heads, heading, alive, 0)) if endgame_on() else -1
    if end >= 0:
        _reuse["tree"] = None
        _probe(start)
        return move_name(end)                                             # sealed off: fill, no search
    tree = _continued_tree(b, heads, heading)
    if tree is None:
        tree = _fresh_forest(_seed(heads, b), shared)
    with_net = net(net_variable)
    if weights is not None and with_net is not None:
        if weights not in _nets:
            crop, w = load_net(weights)
            _nets[weights] = (w, crop)                   # net()'s order
        with_net = _nets[weights] + tuple(with_net[2:])
    options = knobs(seat_of(net_variable))
    leaf_kind = options["leaf"]
    with_value = value_net(net_variable)
    how_straight, prev = straight(net_variable), None
    how_history, hist, shift = ladder(net_variable), None, None
    if how_history is not None:
        if with_net is None:
            raise ValueError(f"{net_variable.replace('MCTS_NET', 'MCTS_LADDER')} needs a net in {net_variable}")
        how_straight, (hist, shift) = None, history_model(b, heads, heading, net_variable)
    elif how_straight is not None:
        how_straight, prev = opponents_model(b, heads, heading, how_straight, count(net_variable), net_variable,
                                             carry(net_variable), prev_known(net_variable))
    if callable(steer) and how_straight is not None:              # maps relative to this search's own table
        steer = steer(how_straight, prev, b, heads, heading)
    if steer is not None and how_straight is not None:          # steer_on: the riders and bands that have a map
        options = dict(options, steer=steer, steer_beta=1.0,
                       steer_on=np.ascontiguousarray((steer != 0).reshape(steer.shape[0], steer.shape[1], -1).any(-1)))
    if with_value is not None and with_net is None:
        raise ValueError(f"{net_variable.replace('MCTS_NET', 'MCTS_VALUE')} needs a net in {net_variable}")
    with_student = student.root(b, heads, heading, alive) if student is not None else None
    if with_student is not None and with_net is None:
        raise ValueError(f"the student needs a net in {net_variable}")
    cut = root_cut(net_variable)
    if cut is not None and with_net is not None and tree[3][0, 0] == 1:   # a fresh root: preset its priors
        from submission.agents.mcts.optimized import nb_net_input, nb_net_policy
        from submission.agents.mcts.value import root_cut_priors
        weights, crop = with_net[0], with_net[1]
        p = nb_net_policy(weights, nb_net_input(b, heads, heading, alive, 0, crop))
        tree[5][:, 0, :] = root_cut_priors(b, heads, heading, alive, 0, p, CUT_RATIO, cut)
    if root_prior is not None and with_net is not None and tree[3][0, 0] == 1:   # a fresh root: the MLP's priors
        from submission.agents.mcts import fovea_root
        from submission.agents.mcts.optimized import nb_net_input
        from submission.agents.mcts.optimized import nb_net_policy
        prior_weights, k = root_prior
        x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
        p_net = nb_net_policy(with_net[0], nb_net_input(b, heads, heading, alive, 0, with_net[1]))
        tree[5][:, 0, :] = fovea_root.blend(p_net, fovea_root.policy(prior_weights, x), k)
    fovea = None
    if node_prior is not None and with_net is not None:
        from submission.agents.mcts import fovea_root
        fovea = fovea_root.search_args(node_prior, b, heads, heading, alive, 0)
    pinned = pinned_iterations(b, heads, alive)
    if pinned:
        total = max(pinned, MIN_ITERATIONS)
        merges = merge_parts()
        parts = merges if merges > 1 else (SYNC_CHECKPOINTS if sync_on() else 1)
        scratch = _merge_scratch() if merges > 1 else None
        if scratch is not None:
            scratch[4][0] = 0                   # no base yet: a fresh move's trees hold nothing shared
        for k in range(parts):                  # a search in parts equals the whole (tested)
            _search(tree, b, heads, heading, alive, total * (k + 1) // parts - total * k // parts, with_net,
                    with_value, how_straight, prev, how_history, hist, shift, options, with_student=with_student, fovea=fovea, shared=shared)
            if scratch is not None:
                merge_forest(tree, *scratch, merge_scaled())   # the last part too: the move is chosen from the merged tree
            elif k < parts - 1:
                sync_roots(tree)
        chosen = int(best_move(tree))
        _remember(tree, b, heads, heading, chosen)
        return move_name(chosen)
    first = time.perf_counter()
    if with_student is not None:
        from submission.agents.mcts.student import student_value
        student_value(b, with_student[0], heads, heading, alive, 0, int(alive.sum()), with_student[1],
                      with_student[2], with_student[3:])
    elif with_value is not None:
        learned_value(b, heads, alive, 0, int(alive.sum()), with_value)
    else:
        (life_value if leaf_kind == LEAF_LIFE else leaf_value)(b, heads, alive, alive, 0, int(alive.sum()))
    fill = time.perf_counter() - first              # an iteration that reaches a leaf costs about this;
                                                    # one ending in our death far less, and a search whose
                                                    # first chunks were all deaths once overshot by 650 ms
    first = time.perf_counter()
    _search(tree, b, heads, heading, alive, MIN_ITERATIONS, with_net, with_value, how_straight, prev,
            how_history, hist, shift, options, with_student=with_student, fovea=fovea, shared=shared)
    done = MIN_ITERATIONS
    now = time.perf_counter()
    latest = (now - first) / MIN_ITERATIONS         # seconds per iteration; timed without the setup,
    rate = max(latest, fill)                        # which once inflated it for good
    while True:
        chunk = min(int((deadline - now) / (FRACTION * rate)), CAPACITY - done - 1)
        if chunk < 1 or now + 2 * rate * chunk > deadline:
            break
        _search(tree, b, heads, heading, alive, chunk, with_net, with_value, how_straight, prev,
                how_history, hist, shift, options, with_student=with_student, fovea=fovea, shared=shared)
        if sync_on():
            sync_roots(tree)
        done += chunk
        later = time.perf_counter()
        last, latest = latest, (later - now) / chunk
        rate = max(last, latest, fill)  # recent, not the worst ever: a small chunk's rate is mostly the
        now = later                     # launch, and would keep every later chunk small
    chosen = int(best_move(tree))
    _remember(tree, b, heads, heading, chosen)
    move = move_name(chosen)
    _late["worst"] = max(_late["worst"], time.perf_counter() - deadline)
    return move


def _seed(heads, b):
    """From the position, so a replayed game searches the same random futures."""
    return (int(heads[0, 0]) * 131 + int(heads[0, 1])) * 1_000_003 + int(b.sum())


_warm_up()
