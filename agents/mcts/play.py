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
MCTS_LEAF=life evaluates the leaves by expected lifetime (standard.life_value) instead of territory.
A setting can differ per seat, to seat variants in one game: play_b reads MCTS_<NAME>_B before MCTS_<NAME>
(play_c _C, play_d _D), for LEAF and PUCT as MCTS_NET_B already does for the net.
MCTS_NET names a policy net (agents.mcts.train.train.export) whose move probabilities lead the search
as PUCT priors, with MCTS_PUCT its constant; unset, play() uses DEFAULT_NET, and set empty the search is
plain UCB1. With a net, MCTS_OPPONENTS=r makes the simulated opponents within r cells move by it too
(DEFAULT_OPPONENTS with the default net, 0 otherwise: at random).

Tree reuse (as PopOut's), off unless MCTS_REUSE=1 (with random opponents it did not help; see the README): after a search the tree is kept, and on the next call, if the position continues
the last one (our head where the chosen move put it, the board only grown), the played move's subtree
becomes the new root. Anything else (a new game, a module reloaded between moves) starts a fresh tree.
"""

import os
import time
from pathlib import Path

import numpy as np

from tron.encoding import DC, DR, TURN, from_protocol, move_name

try:
    from agents.mcts.optimized import clear_forest, new_forest
    from agents.mcts.optimized import nb_endgame_move as endgame_move
    from agents.mcts.optimized import nb_forest_best_move as best_move
    from agents.mcts.optimized import nb_forest_reroot as reroot
    from agents.mcts.optimized import nb_forest_search as search
    from agents.mcts.optimized import nb_forest_search_net as search_net
    from agents.mcts.optimized import nb_leaf_value as leaf_value
    from agents.mcts.optimized import nb_life_value as life_value
    from agents.mcts.optimized import nb_policy as policy
    from agents.mcts.optimized import nb_sync_roots as sync_roots
except ModuleNotFoundError as e:
    if e.name != "numba":
        raise
    from agents.mcts.standard import clear_forest, endgame_move, leaf_value, life_value, new_forest, policy
    from agents.mcts.standard import forest_best_move as best_move
    from agents.mcts.standard import forest_reroot as reroot
    from agents.mcts.standard import forest_search as search
    from agents.mcts.standard import forest_search_net as search_net
    from agents.mcts.standard import sync_roots
from agents.mcts.standard import LEAF_LIFE, LEAF_TERRITORY, load_net

CAPACITY = 1 << 17       # nodes per tree; one per iteration, so far above what a move's budget reaches
MIN_ITERATIONS = 3       # every root move tried once before the clock may stop the search
FRACTION = 4             # a chunk is sized to take 1/FRACTION of the time left at the slowest rate seen, so
                         # chunks shrink toward the deadline: each launch of the parallel search costs
                         # ~0.4 ms (TBB), so fixed chunks of 16 cost 19% of the iterations; and chunks sized
                         # by the average rate once overshot a 0.9 s budget by up to 132 ms on 128²


SYNC_CHECKPOINTS = 16    # with MCTS_SYNC=1 and pinned iterations: the search in this many parts, synced between

LIMIT_S = 1.0            # the tournament's move limit (spec §4)
MIN_BUDGET_S = 0.05

_reuse = {"tree": None, "expect": None}   # the last search's forest, and where its move puts our head
_forest = {"trees": None}                 # allocated once per tree count, cleared between moves
_late = {"worst": 0.0}    # the worst lateness measured in this process, seconds (negative: early)


def reserve():
    """Seconds kept for what the clock inside play() cannot see: from our last clock read to the engine
    reading its own. Everything else is measured on the machine, as lateness."""
    return float(os.environ.get("MCTS_RESERVE_S", "0.02"))


def budget():
    pinned = os.environ.get("MCTS_BUDGET_S")
    if pinned:
        return float(pinned)
    return max(MIN_BUDGET_S, LIMIT_S - reserve() - 2 * max(0.0, _late["worst"]))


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


def endgame_on():
    return os.environ.get("MCTS_ENDGAME", "1") != "0"


def pinned_iterations():
    value = os.environ.get("MCTS_ITERATIONS")
    return int(value) if value else 0


def threads():
    """Trees searched in parallel, one per core: the tournament gives each agent the machine's cores."""
    value = os.environ.get("MCTS_THREADS")
    return int(value) if value else (os.process_cpu_count() or 1)


def _fresh_forest(seed):
    trees = threads()
    forest = _forest["trees"]
    if forest is None or forest[0].shape[0] != trees:
        forest = _forest["trees"] = new_forest(trees, CAPACITY, seed)
    else:
        clear_forest(forest, seed)
    return forest


def sync_on():
    return os.environ.get("MCTS_SYNC", "0") == "1"


def reuse_on():
    return os.environ.get("MCTS_REUSE", "0") == "1"


_nets = {}


DEFAULT_NET = ("weights", "net1.npz")   # first in experiments/ranking, full games (2026-11-08), next to this file
DEFAULT_OPPONENTS = 7                   # the radius it was measured with


def net(variable="MCTS_NET", seat=""):
    """(weights, crop, puct, opponent radius) of the net named in `variable`, loaded once per path; None: no net.
    play()'s own variable, unset, means DEFAULT_NET with opponents DEFAULT_OPPONENTS; set empty, no net."""
    path = os.environ.get(variable)
    default = path is None and variable == "MCTS_NET"
    if default:
        path = str(Path(__file__).parent.joinpath(*DEFAULT_NET))
    if not path:
        return None
    if path not in _nets:
        crop, weights = load_net(path)
        _nets[path] = (weights, crop)
    radius = os.environ.get("MCTS_OPPONENTS", str(DEFAULT_OPPONENTS) if default else "0")
    return (*_nets[path], float(setting("PUCT", seat) or "1.0"), int(radius))


def _search(tree, b, heads, heading, alive, iterations, with_net, leaf_kind=LEAF_TERRITORY):
    if with_net is None:
        search(tree, b, heads, heading, alive, 0, iterations, leaf_kind)
    else:
        search_net(tree, b, heads, heading, alive, 0, iterations, *with_net, leaf_kind)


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
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, LEAF_TERRITORY)
    else:
        search(tree, b, heads, heading, alive, 0, 4, LEAF_TERRITORY)
    return tree, b, heads, heading, alive


def _warm_up():
    """Compile (or load the cache) now, at import, never inside play(): everything the agent as configured can
    call during a game. The other search variant and the alone policy (no opponent alive, so the game is over)
    are left out, which halves a cold first import; warm() compiles a variant when an experiment switches."""
    tree, b, heads, heading, alive = warm(net() is not None)
    best_move(tree)
    reroot(tree, int(best_move(tree)))
    sync_roots(tree)
    clear_forest(tree, 2)
    _forest["trees"] = new_forest(threads(), CAPACITY, 0)
    endgame_move(b, heads, heading, alive, 0)
    leaf_value(b, heads, alive, alive, 0, 2)
    life_value(b, heads, alive, alive, 0, 2)


def _no_weights():
    """A net of the shapes load_net returns, to compile the search with priors at import."""
    one, two = np.zeros(1, np.float32), np.zeros((1, 1), np.float32)
    return (np.zeros((3 * 1 * 1 + 1, 1), np.float32), one, two, one, np.zeros((1, 3), np.float32),
            np.zeros(3, np.float32), two, one)


def play(board, position, opponent_heads):
    return _play(board, position, opponent_heads, "MCTS_NET", "")


def play_b(board, position, opponent_heads):
    """play() searching with the net named in MCTS_NET_B: two nets seated in one game."""
    return _play(board, position, opponent_heads, "MCTS_NET_B", "B")


def play_c(board, position, opponent_heads):
    """play() with the net in MCTS_NET_C: a third net in the same game (a tournament of generations)."""
    return _play(board, position, opponent_heads, "MCTS_NET_C", "C")


def play_d(board, position, opponent_heads):
    """play() with the net in MCTS_NET_D, a fourth; left unset, the search runs without a net."""
    return _play(board, position, opponent_heads, "MCTS_NET_D", "D")


def _play(board, position, opponent_heads, net_variable, seat):
    start = time.perf_counter()
    deadline = start + budget()
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    if not opponent_heads:
        _reuse["tree"] = None
        return move_name(int(policy(b, heads, heading, alive, 0, 0.0)))   # alone: the first free move
    end = int(endgame_move(b, heads, heading, alive, 0)) if endgame_on() else -1
    if end >= 0:
        _reuse["tree"] = None
        return move_name(end)                                             # sealed off: fill, no search
    tree = _continued_tree(b, heads, heading)
    if tree is None:
        tree = _fresh_forest(_seed(heads, b))
    with_net = net(net_variable, seat)
    leaf_kind = leaf(seat)
    pinned = pinned_iterations()
    if pinned:
        total = max(pinned, MIN_ITERATIONS)
        parts = SYNC_CHECKPOINTS if sync_on() else 1
        for k in range(parts):                  # a search in parts equals the whole (tested)
            _search(tree, b, heads, heading, alive, total * (k + 1) // parts - total * k // parts, with_net,
                    leaf_kind)
            if k < parts - 1:
                sync_roots(tree)
        chosen = int(best_move(tree))
        _remember(tree, b, heads, heading, chosen)
        return move_name(chosen)
    first = time.perf_counter()
    (life_value if leaf_kind == LEAF_LIFE else leaf_value)(b, heads, alive, alive, 0, int(alive.sum()))
    fill = time.perf_counter() - first              # an iteration that reaches a leaf costs about this;
                                                    # one ending in our death far less, and a search whose
                                                    # first chunks were all deaths once overshot by 650 ms
    first = time.perf_counter()
    _search(tree, b, heads, heading, alive, MIN_ITERATIONS, with_net, leaf_kind)
    done = MIN_ITERATIONS
    now = time.perf_counter()
    latest = (now - first) / MIN_ITERATIONS         # seconds per iteration; timed without the setup,
    rate = max(latest, fill)                        # which once inflated it for good
    while True:
        chunk = min(int((deadline - now) / (FRACTION * rate)), CAPACITY - done - 1)
        if chunk < 1 or now + 2 * rate * chunk > deadline:
            break
        _search(tree, b, heads, heading, alive, chunk, with_net, leaf_kind)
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
