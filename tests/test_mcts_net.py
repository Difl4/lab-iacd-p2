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
    """The default is the full-games leader of experiments/ranking: net1, opponents within 7 cells moved by it."""
    from agents.mcts import play as P
    from agents.mcts.standard import load_net
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.delenv("MCTS_OPPONENTS", raising=False)
    monkeypatch.chdir(tmp_path)                                    # found next to play.py, from any folder
    weights, crop, puct, radius = P.net()
    want_crop, want = load_net(Path(P.__file__).parent / "weights" / "net1.npz")
    assert crop == want_crop and all((a == b).all() for a, b in zip(weights, want))
    assert (puct, radius) == (1.0, 7)
    monkeypatch.setenv("MCTS_OPPONENTS", "0")
    assert P.net()[3] == 0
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
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7)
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
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7)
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
        moves_fn(board, heads, heading, alive, 0, rng, moves, _biased_weights(7, 1), 7, 7)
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
