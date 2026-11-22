"""The network inside the search: the inputs it sees are the training inputs, and its forward pass in
NumPy and Numba equals torch's."""

from pathlib import Path

import numpy as np
import pytest

from agents.mcts import optimized as O
from agents.mcts import standard as S
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.batch import CHANNELS, nb_batch_windows
from tron.optimized.features import nb_rider_window
from tron.standard.features import rider_window


def _positions(count, seed, riders=6, size=24):
    rng = np.random.default_rng(seed)
    out = []
    for g in range(count):
        game = TronGame(riders, size, seed=seed + g)
        for _ in range(int(rng.integers(0, 25))):
            if game.over:
                break
            game.step({r.index: ("forward", "left", "right")[int(rng.integers(0, 3))] for r in game.alive})
        if not game.over:
            out.append(from_game(game))
    return out


@pytest.mark.parametrize("k", [7, 15])
def test_one_riders_window_is_the_batch_window(k):
    """Training windows come from nb_batch_windows; the search builds them one rider at a time."""
    checked = 0
    for board, heads, heading, alive, _ in _positions(20, seed=1):
        batch = np.zeros((1, len(alive), CHANNELS, k, k), np.uint8)
        nb_batch_windows(board[None], heads[None], heading[None], alive[None], np.zeros(1, np.bool_), batch)
        for i in np.flatnonzero(alive):
            one = np.zeros((CHANNELS, k, k), np.uint8)
            nb_rider_window(board, heads, heading, alive, i, one)
            np.testing.assert_array_equal(one, batch[0, i])
            np.testing.assert_array_equal(rider_window(board, heads, heading, alive, i, k), one)
            checked += 1
    assert checked > 50


def _random_weights(rng, inputs, h1, h2):
    shapes = [(inputs, h1), (h1,), (h1, h2), (h2,), (h2, 3), (3,), (h2, 1), (1,)]
    return tuple(rng.normal(0, 0.3, s).astype(np.float32) for s in shapes)


def test_forward_twins_agree():
    rng = np.random.default_rng(0)
    weights = _random_weights(rng, 3 * 7 * 7 + 1, 16, 8)
    for _ in range(20):
        x = rng.random(3 * 7 * 7 + 1).astype(np.float32)
        p_s, v_s = S.net_forward(weights, x)
        p_o, v_o = O.nb_net_forward(weights, x)
        np.testing.assert_allclose(p_o, p_s, rtol=1e-5, atol=1e-6)
        assert v_o == pytest.approx(v_s, rel=1e-5)
        assert p_s.sum() == pytest.approx(1.0) and 0 <= v_s <= 1


def test_net_input_is_the_window_and_the_riders_alive():
    board, heads, heading, alive, _ = _positions(10, seed=2)[0]
    i = int(np.flatnonzero(alive)[0])
    x = O.nb_net_input(board, heads, heading, alive, i, 7)
    np.testing.assert_array_equal(x[:-1], rider_window(board, heads, heading, alive, i, 7).ravel())
    assert x[-1] == pytest.approx(alive.sum() / 17)
    np.testing.assert_array_equal(S.net_input(board, heads, heading, alive, i, 7), x)


def test_exported_weights_reproduce_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from agents.mcts.train import train as T
    model = T.Net(7, (16, 8), 1)
    path = tmp_path / "net.npz"
    T.export(model, 7, path)
    crop, weights = S.load_net(path)
    assert crop == 7
    rng = np.random.default_rng(1)
    x = rng.random((10, 3 * 7 * 7 + 1)).astype(np.float32)
    with torch.no_grad():
        logits, v = model(torch.as_tensor(x))
    for row in range(10):
        p, value = O.nb_net_forward(weights, x[row])
        np.testing.assert_allclose(p, torch.softmax(logits[row], 0).numpy(), rtol=1e-5, atol=1e-6)
        assert value == pytest.approx(float(v[row]), rel=1e-5)


# --- the policy as PUCT priors inside the search -------------------------------------------------

def _biased_weights(k, move, strength=8.0):
    """A net that ignores its input and always prefers `move` (0 forward, 1 left, 2 right)."""
    w = list(_random_weights(np.random.default_rng(0), 3 * k * k + 1, 4, 4))
    w = [np.zeros_like(a) for a in w]
    w[5] = np.full(3, -strength, np.float32)
    w[5][move] = strength
    return tuple(w)


def _open_position():
    game = TronGame(2, 32, seed=1)
    return from_game(game)[:4]


@pytest.mark.parametrize("twin", ["standard", "optimized"])
@pytest.mark.parametrize("move", [1, 2])
def test_priors_steer_the_search_toward_the_nets_move(twin, move):
    new_tree, search_net = (S.new_tree, S.search_net) if twin == "standard" else (O.new_tree, O.nb_search_net)
    board, heads, heading, alive = _open_position()
    tree = new_tree(1024, seed=3)
    search_net(tree, board, heads, heading, alive, 0, 300, _biased_weights(7, move), 7, 1.0)
    child, visits = tree[S.CHILD], tree[S.VISITS]
    root = [0 if child[0, a] < 0 else int(visits[child[0, a]]) for a in range(3)]
    assert root[move] > 0.8 * sum(root)


def test_without_priors_the_search_is_unchanged():
    """puct 0: plain UCB1, exactly the search without a net, and no prior is ever computed."""
    for board, heads, heading, alive, _ in _positions(10, seed=3):
        me = int(np.flatnonzero(alive)[0])
        for new_tree, search, search_net in ((S.new_tree, S.search, S.search_net),
                                             (O.new_tree, O.nb_search, O.nb_search_net)):
            plain, net = new_tree(512, seed=9), new_tree(512, seed=9)
            search(plain, board, heads, heading, alive, me, 80)
            search_net(net, board, heads, heading, alive, me, 80, _biased_weights(7, 2), 7, 0.0)
            for a, b in zip(plain, net):
                np.testing.assert_array_equal(a, b)
            assert (net[S.PRIOR] == -1).all()


def test_the_roots_prior_is_the_net_on_the_root():
    board, heads, heading, alive = _open_position()
    weights = _random_weights(np.random.default_rng(4), 3 * 7 * 7 + 1, 16, 8)
    tree = O.new_tree(256, seed=1)
    O.nb_search_net(tree, board, heads, heading, alive, 0, 20, weights, 7, 1.0)
    p, _ = O.nb_net_forward(weights, O.nb_net_input(board, heads, heading, alive, 0, 7))
    np.testing.assert_allclose(tree[S.PRIOR][0], p, rtol=1e-6)
    expanded = tree[S.VISITS][: tree[S.META][S.NODES]] > 1
    assert (tree[S.PRIOR][: len(expanded)][expanded] >= 0).all()   # every node searched through has one


def test_net_search_twins_agree():
    for board, heads, heading, alive, _ in _positions(10, seed=5):
        me = int(np.flatnonzero(alive)[0])
        weights = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        a, b = S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8)
        S.forest_search_net(a, board, heads, heading, alive, me, 60, weights, 7, 1.0)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, weights, 7, 1.0)
        S.forest_reroot(a, 1)
        O.nb_forest_reroot(b, 1)
        S.forest_search_net(a, board, heads, heading, alive, me, 30, weights, 7, 1.0)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 30, weights, 7, 1.0)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5)


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_reroot_and_clear_carry_the_priors(twin):
    new_forest, search_net, reroot, clear = (
        (S.new_forest, S.forest_search_net, S.forest_reroot, S.clear_forest) if twin == "standard"
        else (O.new_forest, O.nb_forest_search_net, O.nb_forest_reroot, O.clear_forest))
    board, heads, heading, alive = _open_position()
    weights = _random_weights(np.random.default_rng(6), 3 * 7 * 7 + 1, 16, 8)
    forest = new_forest(2, 256, seed=1)
    search_net(forest, board, heads, heading, alive, 0, 60, weights, 7, 1.0)
    child, prior = forest[S.CHILD], forest[S.PRIOR]
    kept = prior[0, child[0, 0, 2]].copy()
    reroot(forest, 2)
    np.testing.assert_array_equal(prior[0, 0], kept)
    clear(forest, 3)
    for x, y in zip(forest, new_forest(2, 256, seed=3)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("move", ["left", "right"])
def test_play_searches_with_the_net_named_in_mcts_net(monkeypatch, tmp_path, move):
    from agents.mcts import play as P
    path = tmp_path / "net.npz"
    np.savez(path, crop=7, **dict(zip(S.NET_ARRAYS, _biased_weights(7, ("left", "right").index(move) + 1))))
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "2")
    monkeypatch.setenv("MCTS_NET", str(path))
    game = TronGame(2, 32, seed=1)
    assert P.play(*game.observation(0)) == move


def test_play_b_searches_with_the_net_in_mcts_net_b_beside_play_in_one_process(monkeypatch, tmp_path):
    """Two nets in one game (a head-to-head between generations): each entry point keeps its own."""
    from agents.mcts import play as P
    for move in ("left", "right"):
        np.savez(tmp_path / f"{move}.npz", crop=7,
                 **dict(zip(S.NET_ARRAYS, _biased_weights(7, ("left", "right").index(move) + 1))))
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "2")
    monkeypatch.setenv("MCTS_NET", str(tmp_path / "left.npz"))
    monkeypatch.setenv("MCTS_NET_B", str(tmp_path / "right.npz"))
    observation = TronGame(2, 32, seed=1).observation(0)
    assert [P.play(*observation), P.play_b(*observation), P.play(*observation)] == ["left", "right", "left"]


@pytest.mark.parametrize("entry, variable", [("play_c", "MCTS_NET_C"), ("play_d", "MCTS_NET_D")])
def test_every_extra_entry_point_searches_with_its_own_net(monkeypatch, tmp_path, entry, variable):
    """Up to four nets (or no net) seated in one game: a tournament of every generation at once."""
    from agents.mcts import play as P
    for move in ("left", "right"):
        np.savez(tmp_path / f"{move}.npz", crop=7,
                 **dict(zip(S.NET_ARRAYS, _biased_weights(7, ("left", "right").index(move) + 1))))
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "2")
    monkeypatch.setenv("MCTS_NET", str(tmp_path / "left.npz"))
    monkeypatch.setenv(variable, str(tmp_path / "right.npz"))
    observation = TronGame(2, 32, seed=1).observation(0)
    extra = getattr(P, entry)
    assert [P.play(*observation), extra(*observation), P.play(*observation)] == ["left", "right", "left"]


def test_play_searches_with_the_tournament_net_unless_told_otherwise(monkeypatch, tmp_path):
    """The default is the full-games leader of experiments/ranking, net1; it moves no opponent (the table does)."""
    from agents.mcts import play as P
    from agents.mcts.standard import load_net
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.delenv("MCTS_OPPONENTS", raising=False)
    monkeypatch.chdir(tmp_path)                                    # found next to play.py, from any folder
    weights, crop, puct, radius = P.net()
    want_crop, want = load_net(Path(P.__file__).parent / "weights" / "net1.npz")
    assert crop == want_crop and all((a == b).all() for a, b in zip(weights, want))
    assert (puct, radius) == (1.0, 0)
    monkeypatch.setenv("MCTS_OPPONENTS", "7")
    assert P.net()[3] == 7
    monkeypatch.setenv("MCTS_NET", "")
    assert P.net() is None                                         # empty: the plain search
    monkeypatch.delenv("MCTS_NET_B", raising=False)
    assert P.net("MCTS_NET_B") is None                             # the extra seats keep no net by default


def test_a_move_with_the_real_net_compiles_nothing(monkeypatch):
    """The import-time warm-up must compile the signature the shipped weights call, not a near miss."""
    from agents.mcts import play as P
    if not hasattr(P.search_net, "signatures"):
        pytest.skip("the readable twin compiles nothing")
    monkeypatch.setenv("MCTS_NET", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    before = len(P.search_net.signatures)
    P.play(*TronGame(4, 64, seed=2).observation(0))
    assert len(P.search_net.signatures) == before


# --- the policy as the model of nearby opponents ------------------------------------------------

def _two_riders_apart(distance):
    """Rider 0 and rider 1 on an empty 32² board, `distance` cells apart in a row, both facing north."""
    board = np.zeros((32, 32), np.uint8)
    heads = np.array([[16, 4], [16, 4 + distance]], np.int32)
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, np.zeros(2, np.int8), np.ones(2, np.bool_)


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_nearby_opponent_moves_by_the_net(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(3)
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    chosen = []
    for _ in range(300):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_))
        chosen.append(int(moves[1]))
    assert chosen.count(1) > 0.97 * len(chosen)              # left, as the net says


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_far_opponent_still_moves_at_random(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(12)
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    chosen = []
    for _ in range(300):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_))
        chosen.append(int(moves[1]))
    assert all(chosen.count(m) > 60 for m in range(3))


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_the_net_never_drives_an_opponent_into_a_trail_it_could_avoid(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(3)
    board[16, 6] = 1                                          # rider 1's left (west) is a trail
    rng = np.array([3], np.uint64)
    moves = np.zeros(2, np.int32)
    for _ in range(200):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_))
        assert moves[1] in (0, 2)


def test_radius_zero_is_the_search_without_an_opponent_model():
    for board, heads, heading, alive, _ in _positions(8, seed=7):
        me = int(np.flatnonzero(alive)[0])
        w = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        for new_tree, search_net in ((S.new_tree, S.search_net), (O.new_tree, O.nb_search_net)):
            a, b = new_tree(512, seed=2), new_tree(512, seed=2)
            search_net(a, board, heads, heading, alive, me, 60, w, 7, 1.0)
            search_net(b, board, heads, heading, alive, me, 60, w, 7, 1.0, 0)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)


def test_opponent_model_twins_agree():
    for board, heads, heading, alive, _ in _positions(10, seed=8):
        me = int(np.flatnonzero(alive)[0])
        w = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        a, b = S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8)
        S.forest_search_net(a, board, heads, heading, alive, me, 60, w, 7, 1.0, 5)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, w, 7, 1.0, 5)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5)


def test_play_models_nearby_opponents_only_when_asked(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_NET", "agents/mcts/weights/net0.npz")
    monkeypatch.delenv("MCTS_OPPONENTS", raising=False)
    assert P.net()[3] == 0
    monkeypatch.setenv("MCTS_OPPONENTS", "7")
    assert P.net()[3] == 7


def test_a_move_with_the_opponent_model_compiles_nothing(monkeypatch):
    from agents.mcts import play as P
    if not hasattr(P.search_net, "signatures"):
        pytest.skip("the readable twin compiles nothing")
    monkeypatch.setenv("MCTS_NET", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_OPPONENTS", "7")
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    before = len(P.search_net.signatures)
    P.play(*TronGame(4, 64, seed=2).observation(0))
    assert len(P.search_net.signatures) == before


# --- the policy as the model of the nearest opponents that can reach us --------------------------

def _walled_position():
    """Rider 0 at (8, 4) on a 16² board. Rider 1 is 3 columns away but behind a wall with one far gap (a long way
    round), rider 2 is 5 rows away in the open, rider 3 sits in a closed box."""
    board = np.zeros((16, 16), np.uint8)
    board[:, 6] = 1                                           # a wall between riders 0 and 1 ...
    board[:, 12] = 1                                          # ... and a second one closing the torus the other way
    board[0, 6] = 0                                           # the only gap, 8 rows from both
    heads = np.array([[8, 4], [8, 7], [13, 4], [3, 9]], np.int32)
    board[2:5, 8:11] = 1                                      # rider 3's box
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, np.ones(4, np.bool_)


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_the_nearest_opponents_are_ranked_by_steps_through_free_cells_and_must_reach_us(twin):
    nearest = S.nearest_reachable if twin == "standard" else O.nb_nearest_reachable
    board, heads, alive = _walled_position()
    assert nearest(board, heads, alive, 0, 1).tolist() == [False, False, True, False]    # not rider 1, nearer in a line
    assert nearest(board, heads, alive, 0, 2).tolist() == [False, True, True, False]
    assert nearest(board, heads, alive, 0, 9).tolist() == [False, True, True, False]     # the boxed rider: never
    alive[2] = False
    assert nearest(board, heads, alive, 0, 1).tolist() == [False, True, False, False]    # nor a dead one


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_chosen_opponent_moves_by_the_net_however_far(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(12)
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    picked = []
    for _ in range(300):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, -1, np.array([False, True]))
        picked.append(int(moves[1]))
    assert picked.count(1) > 0.97 * len(picked)               # left, as the net says, 12 cells away


def test_nearest_opponent_model_twins_agree_and_differ_from_no_model():
    differ = 0
    for board, heads, heading, alive, _ in _positions(10, seed=8):
        me = int(np.flatnonzero(alive)[0])
        w = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        a, b, c = S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8)
        S.forest_search_net(a, board, heads, heading, alive, me, 60, w, 7, 1.0, -2)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, w, 7, 1.0, -2)
        O.nb_forest_search_net(c, board, heads, heading, alive, me, 60, w, 7, 1.0, 0)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5)
        differ += not np.array_equal(b[2], c[2])
    assert differ >= 5                                        # the model changes the search where someone can reach us


def test_each_entry_reads_its_own_opponent_model(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_NET", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_NET_B", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_OPPONENTS", "7")
    monkeypatch.delenv("MCTS_OPPONENTS_B", raising=False)
    assert (P.net()[3], P.net("MCTS_NET_B")[3]) == (7, 7)     # one setting for every entry, as before
    monkeypatch.setenv("MCTS_OPPONENTS_B", "-2")              # the two nearest that can reach us
    assert (P.net()[3], P.net("MCTS_NET_B")[3]) == (7, -2)


# --- the opponents the net does not move: straight on more often than a coin would have them ----

@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_an_opponent_the_net_does_not_move_keeps_straight_as_often_as_asked(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(12)
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    picked = []
    for _ in range(3000):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_), S.straight_table(0.7), np.zeros(2, np.int32))
        picked.append(int(moves[1]))
    assert 0.66 < picked.count(0) / len(picked) < 0.74        # forward 0.7 of the time, not the net's left
    assert abs(picked.count(1) - picked.count(2)) < 150       # the rest split evenly between the turns
    board[15, 16] = 1                                         # rider 1 (at 16, 16, facing north): forward is a trail
    picked = []
    for _ in range(600):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_), S.straight_table(0.7), np.zeros(2, np.int32))
        picked.append(int(moves[1]))
    assert picked.count(0) == 0 and all(picked.count(m) > 220 for m in (1, 2))


def test_straight_opponent_twins_agree_and_differ_from_the_coin():
    looked = 0
    for board, heads, heading, alive, _ in _positions(10, seed=8):
        me = int(np.flatnonzero(alive)[0])
        w = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        for opponents in (0, -1):
            if opponents == -1 and alive.sum() == 2:          # the only opponent is the net's: nobody left to bias
                continue
            a, b, c = (S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8))
            S.forest_search_net(a, board, heads, heading, alive, me, 60, w, 7, 1.0, opponents, straight=S.straight_table(0.7))
            O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, w, 7, 1.0, opponents, straight=S.straight_table(0.7))
            O.nb_forest_search_net(c, board, heads, heading, alive, me, 60, w, 7, 1.0, opponents)
            for x, y in zip(a, b):
                np.testing.assert_allclose(x, y, rtol=1e-5)
            assert not np.array_equal(b[2], c[2])
            looked += 1
    assert looked >= 8


def test_each_entry_reads_how_straight_its_other_opponents_go(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_STRAIGHT", raising=False)
    monkeypatch.delenv("MCTS_STRAIGHT_B", raising=False)
    monkeypatch.delenv("MCTS_NET", raising=False)
    default = P.straight()                                    # play() as submitted: the other teams' table
    assert default.shape == (2, 2, 5) and default[0, 1, 4] > 0.8 and P.straight("MCTS_NET_B") is None
    monkeypatch.setenv("MCTS_NET", "agents/mcts/weights/net0.npz")
    assert P.straight() is None                               # another net: nothing it was not asked for
    monkeypatch.delenv("MCTS_NET")
    monkeypatch.setenv("MCTS_STRAIGHT", "")
    assert P.straight() is None                               # set empty: any free move alike
    monkeypatch.setenv("MCTS_STRAIGHT_B", "0.7")
    assert P.straight() is None and np.array_equal(P.straight("MCTS_NET_B"), np.full((2, 2, 5), 0.7))
    monkeypatch.setenv("MCTS_STRAIGHT_B", "agents/mcts/weights/straight_staff.json")
    table = P.straight("MCTS_NET_B")
    assert table.shape == (2, 2, 5) and 0.3 < table[0, 1, 0] < 0.4 and table[0, 1, 4] > 0.9   # one cell ahead vs open


def test_a_move_with_straight_opponents_compiles_nothing(monkeypatch):
    import importlib
    from agents.mcts import play as P
    if not hasattr(P.search_net, "signatures"):
        pytest.skip("the readable twin compiles nothing")
    monkeypatch.setenv("MCTS_NET_B", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_STRAIGHT_B", "0.7")
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    P = importlib.reload(P)                                   # the warm-up reads the variables at import
    before = len(P.search_net.signatures)
    P.play_b(*TronGame(4, 64, seed=2).observation(0))
    assert len(P.search_net.signatures) == before


# --- the table: straight on by the rider's previous move, its free moves and the wall ahead -----------

@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_an_opponent_keeps_straight_by_the_table_cell_of_its_state(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(12)
    table = np.full((2, 2, 5), 0.5)
    table[1, 1, 0] = 0.2                                      # just turned, three free, a wall one cell ahead
    table[0, 1, 4] = 0.9                                      # went straight, three free, open ahead
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    picked = []
    for _ in range(3000):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_), table, np.zeros(2, np.int32))
        picked.append(int(moves[1]))
    assert 0.86 < picked.count(0) / len(picked) < 0.94        # rider 1 (16, 16, facing north) has open space ahead
    board[14, 16] = 1                                         # a wall one cell ahead of its next cell: wall ahead = 1
    picked = []
    for _ in range(3000):
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_), table, np.ones(2, np.int32))
        picked.append(int(moves[1]))
    assert 0.16 < picked.count(0) / len(picked) < 0.24


def _driven(riders, turns, seed, drive):
    """A game of `riders` moved by drive(game, rider) -> move name, seen from seat 0: per turn, the arrays of its
    play() call and the moves the living riders then made (by rider index)."""
    from tron.encoding import from_protocol
    game = TronGame(riders, 64, seed=seed)
    out = []
    for _ in range(turns):
        b, heads, heading, _ = from_protocol(*game.observation(0))
        order = [0] + [r.index for r in game.alive if r.index != 0]
        moves = {r.index: drive(game, r) for r in game.alive}
        out.append((b, heads, heading, order, moves))
        game.step(moves)
        if game.over or not game.riders[0].alive:
            break
    return out


def _zigzag(game, rider):
    return ("forward", "left", "forward", "right")[(game.turn + rider.index) % 4] if rider.index else "forward"


def test_the_previous_move_is_the_one_each_rider_really_made():
    from agents.mcts import play as P
    calls = _driven(5, 30, 4, _zigzag)
    assert len(calls) == 30
    turned = 0
    for (_, was, was_heading, order0, moves), (_, heads, heading, order1, _) in zip(calls, calls[1:]):
        prev, source = P.root_prev(heads, heading, was, was_heading, 64)
        assert [order0[j] for j in source] == order1                     # every rider found again, by where it was
        assert prev.tolist() == [int(moves[i] != "forward") for i in order1]
        turned += int(prev.sum())
    assert turned >= 40                                                  # the riders did turn: the check looked
    heads, heading = calls[1][1], calls[1][2]
    prev, source = P.root_prev(heads, heading, None, None, 64)           # a first call: nothing known
    assert prev.tolist() == [0] * 5 and source.tolist() == [-1] * 5


def test_a_riders_own_rows_shift_with_what_it_was_seen_to_do_and_keep_the_tables_shape():
    table = np.full((2, 2, 5), 0.8)
    table[0, 1, 0] = 0.3                                                 # went straight, three free, at a wall
    seen = np.zeros((3, 2, 3))
    assert np.allclose(S.rider_tables(table, seen, 20.0), np.tile(table, (3, 1, 1)))   # nothing seen: the table
    seen[1, 0] = (50, 50, 40)                                            # rider 1: straight 50 of 50, 40 expected
    seen[2, 0] = (50, 20, 40)                                            # rider 2: 20 of 50
    out = S.rider_tables(table, seen, 20.0)
    assert out.shape == (6, 2, 5) and out.flags.c_contiguous and out.dtype == np.float64
    assert np.allclose(out[[0, 1, 3, 5]], table[[0, 1, 1, 1]])           # us, and the rows of the move not seen
    assert out[2, 1, 4] > 0.9 and 0.3 < out[2, 1, 0] < out[2, 1, 4]      # more often straight, and still a wall
    assert out[4, 1, 4] < 0.6 and out[4, 1, 0] < 0.3
    assert out.min() > 0 and out.max() < 1


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_table_of_two_rows_per_rider_gives_each_opponent_its_own(twin):
    moves_fn = S.opponent_moves_net if twin == "standard" else O.nb_opponent_moves_net
    board, heads, heading, alive = _two_riders_apart(12)
    table = np.full((4, 2, 5), 0.1)                                      # rows 0-1 ours (unused), 2-3 rider 1's
    table[2] = 0.9                                                       # rider 1 after a straight move
    rng = np.array([7], np.uint64)
    moves = np.zeros(2, np.int32)
    for prev, low, high in ((0, 0.86, 0.94), (1, 0.06, 0.14)):
        picked = []
        for _ in range(3000):
            moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7, np.zeros(2, np.bool_), table, np.full(2, prev, np.int32))
            picked.append(int(moves[1]))
        assert low < picked.count(0) / len(picked) < high


def test_each_opponent_is_counted_on_the_decisions_it_had_and_its_table_follows(monkeypatch):
    from agents.mcts import play as P
    P._seats.clear()
    table = np.full((2, 2, 5), 0.6)
    calls = _driven(4, 25, 4, lambda game, rider: "forward")             # nobody ever turns
    for b, heads, heading, _, _ in calls:
        tables, prev = P.opponents_model(b, heads, heading, table, 20.0)
    seen = next(iter(P._seats.values()))["seen"]
    assert len(P._seats) == 1 and len(calls) == 25
    assert seen[1:, 0, 0].tolist() == [24.0] * 3                         # one decision a turn since the first call
    assert seen[1:, 0, 1].tolist() == [24.0] * 3 and np.allclose(seen[1:, 0, 2], 24 * 0.6)
    assert not seen[0].any() and not seen[:, 1].any()                    # not us; nobody was seen after a turn
    assert tables.shape == (8, 2, 5) and (tables[[2, 4, 6]] > 0.8).all() and np.allclose(tables[[3, 5, 7]], 0.6)
    assert prev.tolist() == [0] * 4

    P._seats.clear()
    monkeypatch.setattr(P, "isolated", lambda *a: True)                  # sealed off: it fills, another habit
    for b, heads, heading, _, _ in calls:
        tables, _ = P.opponents_model(b, heads, heading, table, 20.0)
    assert not next(iter(P._seats.values()))["seen"].any() and np.allclose(tables, 0.6)


def test_a_forced_move_is_not_a_decision(monkeypatch):
    from agents.mcts import play as P
    P._seats.clear()
    board = np.zeros((16, 16), np.uint8)
    heads = np.array([[2, 2], [8, 8]], np.int32)
    heading = np.array([1, 0], np.int8)                                  # rider 1 faces north
    board[2, 2] = board[8, 8] = board[2, 1] = 1
    board[8, 7] = board[8, 9] = 1                                        # both of its turns are trails
    P.opponents_model(board, heads, heading, np.full((2, 2, 5), 0.6), 20.0)
    board = board.copy()
    heads = np.array([[2, 3], [7, 8]], np.int32)
    board[2, 3] = board[7, 8] = 1
    P.opponents_model(board, heads, heading, np.full((2, 2, 5), 0.6), 20.0)
    assert not P._seats[(2, 3)]["seen"].any()


def test_two_of_our_riders_in_one_process_keep_their_own_memory_and_a_new_game_starts_over():
    from agents.mcts import play as P
    from tron.encoding import from_protocol
    P._seats.clear()
    table = np.full((2, 2, 5), 0.6)
    game = TronGame(4, 64, seed=4)
    for turn in range(12):
        for seat in (0, 1):                                              # an arena: both seats call every turn
            b, heads, heading, _ = from_protocol(*game.observation(seat))
            _, prev = P.opponents_model(b, heads, heading, table, 20.0)
            order = [seat] + [r.index for r in game.alive if r.index != seat]
            if turn:
                assert prev.tolist() == [int(moves[i] != "forward") for i in order]
        moves = {r.index: _zigzag(game, r) for r in game.alive}
        game.step(moves)
    assert len(P._seats) == 2 and all(v["seen"][1:, :, 0].sum() > 20 for v in P._seats.values())
    fresh = TronGame(4, 64, seed=9)
    b, heads, heading, _ = from_protocol(*fresh.observation(0))
    P.opponents_model(b, heads, heading, table, 20.0)
    assert len(P._seats) == 1 and not next(iter(P._seats.values()))["seen"].any()   # the last game's are gone


def test_counting_twins_agree_and_a_counted_move_compiles_nothing(monkeypatch):
    import importlib
    from agents.mcts import play as P
    looked = 0
    for board, heads, heading, alive, _ in _positions(12, seed=8):
        me = int(np.flatnonzero(alive)[0])
        w = _random_weights(np.random.default_rng(me), 3 * 7 * 7 + 1, 16, 8)
        seen = np.zeros((len(alive), 2, 3))
        seen[:, 0] = (30, 5, 25)                                         # everybody turns far more than the table says
        tables = S.rider_tables(S.straight_table(0.7), seen, 20.0)
        a, b, c = (S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8))
        S.forest_search_net(a, board, heads, heading, alive, me, 60, w, 7, 1.0, 0, straight=tables)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, w, 7, 1.0, 0, straight=tables)
        O.nb_forest_search_net(c, board, heads, heading, alive, me, 60, w, 7, 1.0, 0, straight=S.straight_table(0.7))
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5)
        assert not np.array_equal(b[2], c[2])
        looked += 1
    assert looked >= 5
    if not hasattr(P.search_net, "signatures"):
        return
    monkeypatch.setenv("MCTS_NET_B", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_STRAIGHT_B", "0.7")
    monkeypatch.setenv("MCTS_COUNT_B", "20")
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    P = importlib.reload(P)
    game = TronGame(4, 64, seed=2)
    P.play_b(*game.observation(0))                                       # a first call, then one that has counted
    dispatchers = {n: f for n, f in list(vars(O).items()) + list(vars(P).items()) if hasattr(f, "signatures")}
    before = {n: len(f.signatures) for n, f in dispatchers.items()}
    game.step({r.index: "forward" for r in game.alive})
    P.play_b(*game.observation(0))
    assert next(iter(P._seats.values()))["seen"][1:, 0, 0].sum() >= 1
    assert {n: len(f.signatures) for n, f in dispatchers.items()} == before


def test_a_later_game_starts_from_what_the_entry_saw_before_only_when_asked():
    from agents.mcts import play as P
    P._seats.clear()
    P._field.clear()
    table = np.full((2, 2, 5), 0.6)
    for seed in (4, 5):                                                  # two games; nobody ever turns
        for b, heads, heading, _, _ in _driven(4, 25, seed, lambda game, rider: "forward"):
            first = P.opponents_model(b, heads, heading, table, 20.0, "MCTS_NET_E", 40.0)[0] if int(b.sum()) == 4 else first
            P.opponents_model(b, heads, heading, table, 20.0, "MCTS_NET_E", 40.0) if int(b.sum()) > 4 else None
        if seed == 4:
            assert np.allclose(first, 0.6)                               # a first game: only the table
    assert P._field["MCTS_NET_E"][0, 0] == 72 and P._field["MCTS_NET_E"][0, 1] == 72   # 3 opponents, 24 decisions
    assert (first[[2, 4, 6]] > 0.8).all() and np.allclose(first[[3, 5, 7]], 0.6)       # the second begins knowing
    game = TronGame(4, 64, seed=6)
    from tron.encoding import from_protocol
    b, heads, heading, _ = from_protocol(*game.observation(0))
    assert np.allclose(P.opponents_model(b, heads, heading, table, 20.0, "MCTS_NET_D")[0], 0.6)   # not asked
    assert 72 < P._field["MCTS_NET_E"][0, 0] <= 144                      # what was seen (not the 120 carried in)
    assert np.allclose(P.opponents_model(b, heads, heading, table, 20.0, "MCTS_NET_B", 40.0)[0], 0.6)   # another entry


def test_the_previous_move_can_be_forgotten_and_the_submitted_agent_counts(monkeypatch):
    from agents.mcts import play as P
    P._seats.clear()
    calls = _driven(5, 6, 4, _zigzag)
    for b, heads, heading, _, _ in calls:
        _, prev = P.opponents_model(b, heads, heading, np.full((2, 2, 5), 0.6), None, known=False)
        assert not prev.any()
    for name in ("MCTS_NET", "MCTS_STRAIGHT", "MCTS_COUNT", "MCTS_COUNT_B", "MCTS_PREV_B", "MCTS_OPPONENTS"):
        monkeypatch.delenv(name, raising=False)
    assert P.count() == P.DEFAULT_COUNT and P.count("MCTS_NET_B") is None and P.net()[3] == 0
    assert P.prev_known() and P.prev_known("MCTS_NET_B")
    monkeypatch.setenv("MCTS_PREV_B", "0")
    monkeypatch.setenv("MCTS_COUNT", "")
    assert not P.prev_known("MCTS_NET_B") and P.count() is None
    monkeypatch.delenv("MCTS_COUNT")
    monkeypatch.setenv("MCTS_STRAIGHT", "")
    assert P.count() is None                                             # no table: nothing to move


def test_with_the_probe_on_a_sealed_off_move_in_a_later_game_takes_a_step_longer_and_by_default_none(monkeypatch):
    """The probe answered (one process plays a run's four games, 16-21 Nov) and is off unless MCTS_PROBE=1."""
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    monkeypatch.setenv("MCTS_PROBE", "1")
    slept = []
    monkeypatch.setattr(P.time, "sleep", slept.append)
    sealed = np.ones((128, 128), np.uint8)
    sealed[40:50, 40:50] = 0
    sealed[90:100, 90:100] = 0
    sealed[45, 45] = sealed[95, 95] = 1
    P._games["seen"] = 0
    for game in range(1, 6):
        P.play(*TronGame(4, 64, seed=game).observation(0))                 # a first call: a game begins
        assert P._games["seen"] == game
        before = len(slept)
        assert P.play(sealed, (45, 45, "north"), [(95, 95, "south")]) in ("forward", "left", "right")
        waits = slept[before:]
        want = min(0.1 * (game - 1), 0.3)
        assert (waits == []) if game == 1 else (len(waits) == 1 and want - 0.05 < waits[0] <= want)
    for off in ("0", None):
        if off is None:
            monkeypatch.delenv("MCTS_PROBE")
        else:
            monkeypatch.setenv("MCTS_PROBE", off)
        before = len(slept)
        P.play(sealed, (45, 45, "north"), [(95, 95, "south")])
        assert len(slept) == before
