"""agents/mm_brs_fast with a learned leaf: our predicted final place instead of territory difference.

The search is the same; only the leaf changes. A position that is not over scores agents.mcts.value.learned_value:
calibrated territory plus a small MLP's correction, from the numbers the territory pass gives (BASIC), predicting our
final place among the riders alive at the leaf, put on the root's scale (riders who died since the root rank below
us). 0 = last of the riders alive at the root, 1 = outlives them all. Won and lost leaves are mm_brs_fast's, +-WIN.

A net with more than the BASIC inputs is a window net: it also reads our 15x15 window (trails, the other heads, the
cells they can enter next, turned to face up as agents/mcts's net1 sees it), flattened after the BASIC numbers, 0/1
and unstandardised so the first layer only adds the cells that are set.

The weights are a file in agents.mcts.value.load_value's format: MM_VALUE (play) and MM_VALUE_B (play_b), by default
agents/mcts/weights/value_basic.npz (trained on MCTS games: experiments/2026-11-10-leaf-value). Nets trained on
minimax games come from experiments/2026-12-05-mm-learned-leaf.
"""

import os
import time
from pathlib import Path

import numpy as np

from agents.mcts.value import BASIC, learned_value, load_value, value_features, value_forward
from agents.mm_brs_fast.search import WIN, _best, _child, _child_of, _ctl, _now, _ordered, _safe_move, clear
from agents.mm_paranoid.search import first_safe_move, nearest_opponents
from agents.mm_paranoid_all import search as base
from tron.encoding import DC, DR, TURN
from tron.optimized._jit import njit
from tron.optimized.features import CHANNELS, OPPONENT_HEADS, OPPONENT_NEXT, TRAILS, _to_window, nb_window_into
from tron.optimized.fill import nb_fill_move, nb_isolated
from tron.optimized.rules import nb_step_undoable, nb_undo_step
from tron.standard.rules import UNDO_COLUMNS

DEFAULT = Path(__file__).resolve().parents[1] / "mcts" / "weights" / "value_basic.npz"
WINDOW = 15                       # the rider's window (agents/mcts's net1 crop): CHANNELS x WINDOW x WINDOW inputs


def weights_from(variable):
    """The weights tuple named by an environment variable (empty or unset: DEFAULT)."""
    return load_value(os.environ.get(variable) or DEFAULT)


WEIGHTS = weights_from("MM_VALUE")
WEIGHTS_B = weights_from("MM_VALUE_B") if os.environ.get("MM_VALUE_B") else WEIGHTS


def policy(board, heads, heading, alive, me, u, weights=None):
    weights = WEIGHTS if weights is None else weights
    if nb_isolated(board, heads, alive, me):
        return int(nb_fill_move(board, heads, heading, me))
    base.deadline = time.perf_counter() + base.TIME_LIMIT
    n = board.shape[0]
    best = first_safe_move(board, heads, heading, me)
    team = nearest_opponents(heads, alive, me, n, len(alive))
    if not team:
        return best
    riders = [me, *team]
    others = [i for i in range(len(alive)) if alive[i] and i not in riders]
    state = (board, heads[riders], heading[riders], np.ones(len(riders), dtype=np.bool_), heads[others])
    clear()
    for depth in range(1, base.MAX_DEPTH + 1):
        try:
            move, value = search(state, depth, weights)
        except base.OutOfTime:
            break
        best = move
        if abs(value) >= base.WIN:
            break
    return best


def search(state, depth, weights=None):
    """(best move, value) of the BRS alpha-beta `depth` rounds deep, on a copy of the board; raises
    base.OutOfTime when the deadline passes first."""
    weights = WEIGHTS if weights is None else weights
    board, heads, heading, alive, others = state
    R = len(alive)
    all_heads = np.concatenate((heads, others)).astype(np.int32)
    all_alive = np.concatenate((alive, np.ones(len(others), np.bool_)))
    moves = np.zeros((depth + 1, R), np.int64)
    undo = np.empty((depth + 1, R, UNDO_COLUMNS), np.int32)
    value = _max_node(board.copy(), all_heads, heading.astype(np.int8), all_alive, R, depth, -np.inf, np.inf, 0,
                      _child, _best, _ctl, moves, undo, base.deadline, weights)
    if _ctl[0]:
        raise base.OutOfTime
    return (int(_best[0]) if _best[0] >= 0 else 0), value


@njit
def leaf_window(board, heads, heading, alive, me, out):
    """out (CHANNELS, WINDOW, WINDOW) = rider `me`'s window turned to face up, as tron.optimized.features'
    nb_rider_window: trails, the other living heads, the cells they can enter next. Riders without a heading (past
    heading's length: those outside the search, which mm_brs_value never has) are seen by their heads only."""
    n = board.shape[0]
    k = out.shape[1]
    r0, c0, h0 = heads[me, 0], heads[me, 1], heading[me]
    nb_window_into(board, r0, c0, h0, out[TRAILS])
    out[OPPONENT_HEADS] = 0
    out[OPPONENT_NEXT] = 0
    for j in range(alive.shape[0]):
        if j == me or not alive[j]:
            continue
        wi, wj = _to_window(n, k, r0, c0, h0, heads[j, 0], heads[j, 1])
        if wi >= 0:
            out[OPPONENT_HEADS, wi, wj] = 1
        if j >= heading.shape[0]:
            continue
        for move in range(3):
            h = (heading[j] + TURN[move]) % 4
            r = (heads[j, 0] + DR[h]) % n
            c = (heads[j, 1] + DC[h]) % n
            if board[r, c] == 0:
                wi, wj = _to_window(n, k, r0, c0, h0, r, c)
                if wi >= 0:
                    out[OPPONENT_NEXT, wi, wj] = 1


@njit
def window_inputs(board, heads, heading, alive, me):
    """A window net's inputs: the BASIC numbers, then the window flattened (0/1)."""
    win = np.zeros((CHANNELS, WINDOW, WINDOW), np.uint8)
    leaf_window(board, heads, heading, alive, me, win)
    x = np.empty(BASIC + CHANNELS * WINDOW * WINDOW)
    x[:BASIC] = value_features(board, heads, alive, me, BASIC, 0)
    flat = win.ravel()
    for i in range(flat.shape[0]):
        x[BASIC + i] = flat[i]
    return x


@njit
def _evaluate(board, all_heads, heading, all_alive, R, depth, ctl, deadline, weights):
    if _now() > deadline:
        ctl[0] = 1
        return 0.0
    if not all_alive[0]:
        return 0.0 if not all_alive[1:R].any() else -WIN - depth
    if not all_alive[1:R].any():
        return WIN + depth
    n0 = all_alive.shape[0]
    if weights[0].shape[0] == BASIC:
        return learned_value(board, all_heads, all_alive, 0, n0, weights)
    # a window net: its place among the riders alive now, put on the root's scale as learned_value does
    v = value_forward(weights, window_inputs(board, all_heads, heading, all_alive, 0))
    a = 0
    for i in range(n0):
        if all_alive[i]:
            a += 1
    return (n0 - 1 - (1.0 - v) * (a - 1)) / (n0 - 1)


@njit
def _max_node(board, all_heads, heading, all_alive, R, depth, alpha, beta, node, child, best, ctl, moves, undo,
              deadline, weights):
    """Our turn (agents/mm_brs_fast _max_node), with the opponents' node for each of our moves inline."""
    if depth == 0 or not all_alive[0] or not all_alive[1:R].any():
        return _evaluate(board, all_heads, heading, all_alive, R, depth, ctl, deadline, weights)
    heads = all_heads[:R]
    alive = all_alive[:R]
    mv = moves[depth]
    rec = undo[depth]
    guess = best[node] if node >= 0 else -1
    value, best_move = -np.inf, -1
    for t in range(3):
        my_move = _ordered(t, guess, 3)
        opp = _child_of(node, my_move, child, ctl)
        # the opponents' node: each living opponent tries its three moves, the others play their first safe move
        mv[0] = my_move
        living = 0
        for i in range(1, R):
            mv[i] = 0
            if alive[i]:
                mv[i] = _safe_move(board, heads, heading, i)
                living += 1
        count = 3 * living
        opp_guess = best[opp] if opp >= 0 else -1
        v, best_branch = np.inf, -1
        b = beta
        for s in range(count):
            branch = _ordered(s, opp_guess, count)
            k, who = branch // 3, 0
            for i in range(1, R):                 # the (branch // 3)-th living opponent
                if alive[i]:
                    if k == 0:
                        who = i
                        break
                    k -= 1
            keep = mv[who]
            mv[who] = branch % 3
            nxt = _child_of(opp, branch, child, ctl) if depth > 1 else -1     # a leaf remembers nothing
            nb_step_undoable(board, heads, heading, alive, mv, rec)
            w = _max_node(board, all_heads, heading, all_alive, R, depth - 1, alpha, b, nxt, child, best, ctl,
                          moves, undo, deadline, weights)
            nb_undo_step(board, heads, heading, alive, rec)
            mv[who] = keep
            if ctl[0]:
                return 0.0
            if w < v:
                v, best_branch = w, branch
            if v <= alpha:
                break
            b = min(b, v)
        if opp >= 0:
            best[opp] = best_branch
        if v > value:
            value, best_move = v, my_move
        if value >= beta:
            break
        alpha = max(alpha, value)
    if node >= 0:
        best[node] = best_move
    return value


def _compile():
    board = np.zeros((8, 8), np.uint8)
    heads = np.array([[1, 1], [5, 5]], np.int32)
    board[1, 1] = board[5, 5] = 1
    state = (board, heads, np.zeros(2, np.int8), np.ones(2, np.bool_), np.zeros((0, 2), np.int32))
    nb_isolated(board, heads, state[3], 0)
    nb_fill_move(board, heads, state[2], 0)
    saved = base.deadline
    base.deadline = time.perf_counter() + 60.0
    clear()
    search(state, 2)
    clear()
    base.deadline = saved


_compile()     # at import, never inside play()
