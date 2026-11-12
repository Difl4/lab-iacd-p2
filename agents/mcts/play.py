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
MCTS_NET names a policy net (agents.mcts.train.train.export) whose move probabilities lead the search
as PUCT priors, with MCTS_PUCT its constant; unset, play() uses DEFAULT_NET, and set empty the search is
plain UCB1. With a net, MCTS_OPPONENTS=r makes the simulated opponents within r cells move by it too
(DEFAULT_OPPONENTS with the default net, 0 otherwise: at random), and MCTS_OPPONENTS=-k the k nearest ones that
can reach us, by steps through free cells, however far (each entry its own when set: MCTS_OPPONENTS_B, ...).
MCTS_STRAIGHT makes the opponents the net does not move keep straight on when they can: a probability p, or a
table file (weights/straight_*.json: P(straight) by the rider's previous move, its free moves and the wall ahead,
experiments/2026-11-12-opponent-model; each rider's previous move is read from where the heads were at the last
call). Unset: any free move alike. Each entry its own: MCTS_STRAIGHT_B, ...; it needs a net.
MCTS_ROOT_CUT=f lowers by f the root priors of moves that cut our reachable space below half the best move's
(agents.mcts.value.root_cut_priors; each entry its own: MCTS_ROOT_CUT_B, ...); it needs a net.
MCTS_VALUE names a learned leaf value (agents.mcts.value, a weights file in weights/) that scores the search's leaves
instead of the territory score; each entry reads its own (play_b: MCTS_VALUE_B, ...). It needs Numba and a net.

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
    from agents.mcts.optimized import nb_policy as policy
    from agents.mcts.optimized import nb_sync_roots as sync_roots
    from agents.mcts.value import learned_value
except ModuleNotFoundError as e:
    if e.name != "numba":
        raise
    from agents.mcts.standard import clear_forest, endgame_move, leaf_value, new_forest, policy
    from agents.mcts.standard import forest_best_move as best_move
    from agents.mcts.standard import forest_reroot as reroot
    from agents.mcts.standard import forest_search as search
    from agents.mcts.standard import forest_search_net as search_net
    from agents.mcts.standard import sync_roots
    learned_value = None                          # the learned leaf value is Numba only (MCTS_VALUE)
from agents.mcts.standard import load_net, straight_table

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
    reading its own. Everything else is measured on the machine, as lateness. 50 ms: on the organiser's clock
    (9 Nov, 6 teams) a 20 ms reserve left 18.7 ms; a 17-team machine is the unknown, and 30 ms more costs 3% of
    the iterations."""
    return float(os.environ.get("MCTS_RESERVE_S", "0.05"))


def budget():
    pinned = os.environ.get("MCTS_BUDGET_S")
    if pinned:
        return float(pinned)
    return max(MIN_BUDGET_S, LIMIT_S - reserve() - 2 * max(0.0, _late["worst"]))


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


def net(variable="MCTS_NET"):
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
    radius = os.environ.get(variable.replace("MCTS_NET", "MCTS_OPPONENTS"),
                            os.environ.get("MCTS_OPPONENTS", str(DEFAULT_OPPONENTS) if default else "0"))
    return (*_nets[path], float(os.environ.get("MCTS_PUCT", "1.0")), int(radius))


_tables = {}


def straight(net_variable="MCTS_NET"):
    """The entry's MCTS_STRAIGHT table (MCTS_NET_B -> MCTS_STRAIGHT_B): a (2, 2, 5) P(straight) array, constant
    for a number, read once from a table file (its "table" maps "prev,free moves,wall bucket" to P); None unset."""
    value = os.environ.get(net_variable.replace("MCTS_NET", "MCTS_STRAIGHT"))
    if not value:
        return None
    try:
        return straight_table(float(value))
    except ValueError:
        pass
    if value not in _tables:
        import json
        table = np.zeros((2, 2, 5))
        for key, p in json.loads(Path(value).read_text())["table"].items():
            prev, nfree, bucket = (int(x) for x in key.split(","))
            table[prev, nfree - 2, bucket - 1] = p
        _tables[value] = table
    return _tables[value]


_last = {"heads": None}      # where every head was at the last call: the opponents' previous moves (root_prev)


def root_prev(heads, heading, last_heads, n):
    """Each rider's move before this position, from where the heads were one call ago: 0 (straight) when a head
    was in the cell behind it, 1 when one was beside it, 0 when nothing is known (a first call, a rider nobody was
    next to). What opponent_moves_net's table conditions on at the root."""
    prev = np.zeros(len(heads), np.int32)
    if last_heads is None or len(last_heads) == 0:
        return prev
    was = {(int(r), int(c)) for r, c in last_heads}
    for i in range(len(heads)):
        r, c, h = int(heads[i, 0]), int(heads[i, 1]), int(heading[i])
        if ((r - int(DR[h])) % n, (c - int(DC[h])) % n) in was:
            continue
        for side in (1, 3):
            g = (h + side) % 4
            if ((r - int(DR[g])) % n, (c - int(DC[g])) % n) in was:
                prev[i] = 1
                break
    return prev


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
        from agents.mcts.value import load_value
        _values[path] = load_value(path)
    return _values[path]


def _search(tree, b, heads, heading, alive, iterations, with_net, with_value=None, how_straight=None, prev=None):
    if how_straight is not None and with_net is not None:
        if with_value is not None:
            search_net(tree, b, heads, heading, alive, 0, iterations, *with_net, with_value, how_straight, prev)
        else:
            search_net(tree, b, heads, heading, alive, 0, iterations, *with_net, straight=how_straight, prev=prev)
    elif with_value is not None:
        search_net(tree, b, heads, heading, alive, 0, iterations, *with_net, with_value)
    elif with_net is None:
        search(tree, b, heads, heading, alive, 0, iterations)
    else:
        search_net(tree, b, heads, heading, alive, 0, iterations, *with_net)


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
    if with_net:
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1)
    else:
        search(tree, b, heads, heading, alive, 0, 4)
    return tree, b, heads, heading, alive


def _warm_up():
    """Compile (or load the cache) now, at import, never inside play(): everything the agent as configured can
    call during a game. The other search variant and the alone policy (no opponent alive, so the game is over)
    are left out, which halves a cold first import; warm() compiles a variant when an experiment switches."""
    tree, b, heads, heading, alive = warm(net() is not None)
    if any(k.startswith("MCTS_ROOT_CUT") and v for k, v in os.environ.items()):
        from agents.mcts.value import root_cut_priors
        root_cut_priors(b, heads, heading, alive, 0, np.ones(3, np.float32), CUT_RATIO, 0.5)
        from agents.mcts.optimized import nb_net_input, nb_net_policy
        nb_net_policy(_no_weights(), nb_net_input(b, heads, heading, alive, 0, 1))   # the root's own prior
    if any(k.startswith("MCTS_STRAIGHT") and v for k, v in os.environ.items()):
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, straight=straight_table(0.5),
                   prev=np.zeros(2, np.int32))
    if any(k.startswith("MCTS_VALUE") and v for k, v in os.environ.items()):
        from agents.mcts.value import no_value
        search_net(tree, b, heads, heading, alive, 0, 4, _no_weights(), 1, 1.0, 1, no_value())
        learned_value(b, heads, alive, 0, 2, no_value())     # play() times one leaf with it before searching
    best_move(tree)
    reroot(tree, int(best_move(tree)))
    sync_roots(tree)
    clear_forest(tree, 2)
    _forest["trees"] = new_forest(threads(), CAPACITY, 0)
    endgame_move(b, heads, heading, alive, 0)
    leaf_value(b, heads, alive, alive, 0, 2)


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


def _play(board, position, opponent_heads, net_variable):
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
    with_net = net(net_variable)
    with_value = value_net(net_variable)
    how_straight = straight(net_variable)
    prev = root_prev(heads, heading, _last["heads"], b.shape[0]) if how_straight is not None else None
    _last["heads"] = heads.copy()
    if with_value is not None and with_net is None:
        raise ValueError(f"{net_variable.replace('MCTS_NET', 'MCTS_VALUE')} needs a net in {net_variable}")
    cut = root_cut(net_variable)
    if cut is not None and with_net is not None and tree[3][0, 0] == 1:   # a fresh root: preset its priors
        from agents.mcts.optimized import nb_net_input, nb_net_policy
        from agents.mcts.value import root_cut_priors
        weights, crop = with_net[0], with_net[1]
        p = nb_net_policy(weights, nb_net_input(b, heads, heading, alive, 0, crop))
        tree[5][:, 0, :] = root_cut_priors(b, heads, heading, alive, 0, p, CUT_RATIO, cut)
    pinned = pinned_iterations()
    if pinned:
        total = max(pinned, MIN_ITERATIONS)
        parts = SYNC_CHECKPOINTS if sync_on() else 1
        for k in range(parts):                  # a search in parts equals the whole (tested)
            _search(tree, b, heads, heading, alive, total * (k + 1) // parts - total * k // parts, with_net, with_value, how_straight, prev)
            if k < parts - 1:
                sync_roots(tree)
        chosen = int(best_move(tree))
        _remember(tree, b, heads, heading, chosen)
        return move_name(chosen)
    first = time.perf_counter()
    if with_value is None:
        leaf_value(b, heads, alive, alive, 0, int(alive.sum()))
    else:
        learned_value(b, heads, alive, 0, int(alive.sum()), with_value)
    fill = time.perf_counter() - first              # an iteration that reaches a leaf costs about this;
                                                    # one ending in our death far less, and a search whose
                                                    # first chunks were all deaths once overshot by 650 ms
    first = time.perf_counter()
    _search(tree, b, heads, heading, alive, MIN_ITERATIONS, with_net, with_value, how_straight, prev)
    done = MIN_ITERATIONS
    now = time.perf_counter()
    latest = (now - first) / MIN_ITERATIONS         # seconds per iteration; timed without the setup,
    rate = max(latest, fill)                        # which once inflated it for good
    while True:
        chunk = min(int((deadline - now) / (FRACTION * rate)), CAPACITY - done - 1)
        if chunk < 1 or now + 2 * rate * chunk > deadline:
            break
        _search(tree, b, heads, heading, alive, chunk, with_net, with_value, how_straight, prev)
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
