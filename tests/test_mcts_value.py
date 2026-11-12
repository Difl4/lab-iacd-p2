"""The learned leaf value: its facts equal the fills they replace, the plug facts measure a gap exactly, its net is
the trained one, and the search uses it only when asked."""

import numpy as np
import pytest

pytest.importorskip("numba")

from agents.mcts import optimized as O  # noqa: E402
from agents.mcts import value as V  # noqa: E402
from tron.optimized.features import nb_territory  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402


def _positions(seed, size=32, riders=6, every=2):
    """Positions of a random game, every `every` turns: (board, heads, alive)."""
    from tron.engine import TronGame
    rng = np.random.default_rng(seed)
    game = TronGame(n_riders=riders, size=size, seed=seed)
    board = np.zeros((size, size), np.uint8)
    starts = [(r.row, r.col) for r in game.riders]
    heads = np.array(starts, np.int32)
    heading = np.array([("north", "east", "south", "west").index(r.direction) for r in game.riders], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(riders, np.bool_)
    death = np.full(riders, -1, np.int32)
    turn, out = 0, []
    while alive.sum() > 1 and turn < 400:
        if turn % every == 0:
            out.append((board.copy(), heads.copy(), alive.copy()))
        turn = nb_step(board, heads, heading, alive, death, turn, rng.integers(0, 3, riders).astype(np.int32))
    return out


def test_one_fill_gives_the_territory_and_who_is_alone():
    checked = 0
    for seed in range(12):
        for board, heads, alive in _positions(seed):
            counts, owner, dist, touched, walls = V.fill(board, heads, alive)
            assert np.array_equal(counts, nb_territory(board, heads, alive))
            assert walls == int(board.sum())
            for me in np.flatnonzero(alive):
                assert (not touched[me]) == nb_isolated(board, heads, alive, me)
                checked += 1
    assert checked > 100


def _room(opponent):
    """A 10x10 room with a one-cell exit at (15, 21); us inside at (12, 12), the opponent at `opponent`."""
    board = np.zeros((128, 128), np.uint8)
    board[10, 10:22] = 1
    board[21, 10:22] = 1
    board[10:22, 10] = 1
    board[10:22, 21] = 1
    board[15, 21] = 0
    heads = np.array([[12, 12], opponent], np.int32)
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, np.ones(2, np.bool_)


def test_the_plug_is_the_rooms_exit_and_the_margin_who_gets_there_first():
    board, heads, alive = _room((80, 80))
    region, kept, lost, steps, margin = V.plug_facts(board, heads, alive, 0)
    assert (kept, lost, steps) == (99, region - 99, 11) and margin > 0          # far: we get there first
    board, heads, alive = _room((15, 25))
    assert V.plug_facts(board, heads, alive, 0)[4] < 0                          # 4 cells away: it does
    board[15, 21] = 1                                                           # sealed: no plug left
    region, kept, lost, steps, margin = V.plug_facts(board, heads, alive, 0)
    assert (region, kept, lost, margin) == (99, 99, 0, 128)


def test_the_corrected_value_is_the_score_it_corrects_until_the_net_says_otherwise():
    assert V.RANK_WEIGHT == O.RANK_WEIGHT
    for board, heads, alive in _positions(3)[:10]:
        f = V.value_features(board, heads, alive, 0, V.BASIC)
        a = int(alive.sum())
        assert f[0] == pytest.approx(O.nb_leaf_value(board, heads, alive, alive, 0, a))
        zero = list(V.no_value())
        zero[8] = np.array([1.0, 0.0])                                          # calibration a = 1, b = 0
        assert V.value_forward(tuple(zero), f) == pytest.approx(min(1.0, max(0.0, f[0])), abs=1e-6)


def test_the_search_scores_leaves_by_the_learned_value_only_when_asked():
    from agents.mcts.standard import load_net
    from pathlib import Path
    weights = Path(V.__file__).parent / "weights"
    crop, net = load_net(str(weights / "net1.npz"))
    value = V.load_value(str(weights / "value_basic.npz"))
    board, heads, alive = _positions(1, size=32)[2]
    heading = np.zeros(len(alive), np.int8)
    trees = []
    for v in (None, value):
        forest = O.new_forest(1, 1 << 12, 7)
        O.nb_forest_search_net(forest, board, heads, heading, alive, 0, 200, net, crop, 1.0, 0, v)
        trees.append(forest[2][0, :forest[3][0, 0]].copy())                     # every node's summed value
    assert len(trees[0]) != len(trees[1]) or not np.allclose(trees[0], trees[1])     # another tree
    forest = O.new_forest(1, 1 << 12, 7)
    O.nb_forest_search_net(forest, board, heads, heading, alive, 0, 200, net, crop, 1.0, 0)
    assert np.array_equal(forest[2][0, :forest[3][0, 0]], trees[0])            # no value given: territory, unchanged


def test_play_needs_a_net_for_a_learned_value(monkeypatch):
    from agents.mcts import play as P
    from tron.engine import TronGame
    monkeypatch.setenv("MCTS_NET_B", "")
    monkeypatch.setenv("MCTS_VALUE_B", str(__import__("pathlib").Path(V.__file__).parent / "weights" / "value_basic.npz"))
    game = TronGame(n_riders=3, size=24, seed=2)
    with pytest.raises(ValueError, match="needs a net"):
        P.play_b(*game.observation(0))


def test_the_local_plug_search_finds_the_same_exit_within_its_reach():
    board, heads, alive = _room((80, 80))
    whole = V.plug_facts(board, heads, alive, 0)
    local = V.plug_facts_local(board, heads, alive, 0, 30)
    assert local[1:] == (99, local[0] - 99, 11, whole[4])                       # same plug, kept cells and margin
    assert local[0] < whole[0]                                                  # only the cells within 30 steps
    board, heads, alive = _room((15, 25))
    assert V.plug_facts_local(board, heads, alive, 0, 30)[4] < 0
    far = V.plug_facts_local(board, heads, alive, 0, 5)                         # the exit is 11 steps away: unseen
    assert far[2] == 0 or far[3] <= 5


def test_a_value_file_without_a_radius_measures_the_whole_region(tmp_path):
    from pathlib import Path
    w = V.load_value(str(Path(V.__file__).parent / "weights" / "value_plugs.npz"))
    assert w[8].shape == (3,) and w[8][2] == 0


def test_the_root_check_lowers_only_a_move_that_cuts_our_space():
    board, heads, alive = _room((80, 80))
    heads[0] = (15, 20)                                          # in the room, facing east, the exit just ahead
    board[15, 20] = 1
    heading = np.array([1, 0], np.int8)                          # forward = through the exit; left/right stay inside
    prior = np.full(3, 1 / 3, np.float32)
    shaped = V.root_cut_priors(board, heads, heading, alive, 0, prior, 0.5, 0.2)
    assert shaped[0] > prior[0] and shaped[1] < prior[1] and shaped[2] < prior[2]   # staying in the room cuts
    assert abs(shaped.sum() - 1) < 1e-6
    board2 = np.zeros((128, 128), np.uint8)                      # an open board: nothing cuts, nothing changes
    board2[heads[:, 0], heads[:, 1]] = 1
    assert np.allclose(V.root_cut_priors(board2, heads, heading, alive, 0, prior, 0.5, 0.2), prior)
