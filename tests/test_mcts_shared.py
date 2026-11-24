"""nb_shared_search_net: one tree searched by several workers at once with virtual loss and atomic updates (21 Nov,
Tiago: the depth of one tree with every core's iterations)."""
import numpy as np

from agents.mcts import play as P
from agents.mcts.optimized import nb_forest_search_net, nb_shared_search_net, tree_seed
from tron.encoding import from_protocol
from tron.engine import TronGame


def _position(seed=81, turns=30):
    game = TronGame(16, 128, seed=seed)
    for _ in range(turns):
        game.step({r.index: "forward" for r in game.alive})
    return from_protocol(*game.observation(0))


def _shared(workers, capacity, seed):
    forest = P.new_forest(1, capacity, seed)
    tree = tuple(x[0] for x in forest)
    rngs = np.array([[tree_seed(seed, w)] for w in range(workers)], np.uint64)
    return forest, tree, rngs


def _search_args():
    with_net = P.net("MCTS_NET")
    return with_net, P.knobs(P.seat_of("MCTS_NET"))


def test_one_worker_builds_the_single_trees_search_exactly():
    b, heads, heading, alive = _position()
    with_net, options = _search_args()
    single = P.new_forest(1, 1 << 14, 9)
    nb_forest_search_net(single, b, heads, heading, alive, 0, 300, *with_net, **options)
    _, tree, rngs = _shared(1, 1 << 14, 9)
    nb_shared_search_net(tree, rngs, b, heads, heading, alive, 0, 300, *with_net, **options)
    n = int(single[3][0, 0])
    assert int(tree[3][0]) == n
    assert np.array_equal(single[0][0, :n], tree[0][:n]) and np.array_equal(single[1][0, :n], tree[1][:n])
    assert np.allclose(single[2][0, :n], tree[2][:n]) and np.array_equal(single[5][0, :n], tree[5][:n])


def _check_tree(tree, total):
    child, visits, value, meta = tree[0], tree[1], tree[2], tree[3]
    n = int(meta[0])
    assert visits[0] == total and int(meta[1]) == total            # no visit lost
    assert np.all(value[:n] <= visits[:n] + 1e-9) and np.all(value[:n] >= -1e-9)   # every value backed up (v in [0, 1])
    kids = child[:n][child[:n] >= 0]
    assert kids.max() < n and len(np.unique(kids)) == len(kids)     # valid, and no node under two parents
    for node in range(n):                                           # a node's visits: its children's + its own leaf
        c = child[node][child[node] >= 0]
        assert visits[c].sum() <= visits[node]


def test_eight_workers_lose_no_visit_and_leave_a_well_formed_tree():
    b, heads, heading, alive = _position(82)
    with_net, options = _search_args()
    _, tree, rngs = _shared(8, 1 << 15, 10)
    nb_shared_search_net(tree, rngs, b, heads, heading, alive, 0, 500, *with_net, **options)
    _check_tree(tree, 8 * 500)


def test_eight_workers_with_the_opponent_table_too():
    b, heads, heading, alive = _position(83, 60)
    with_net, options = _search_args()
    table = P.straight("MCTS_NET")
    _, tree, rngs = _shared(8, 1 << 15, 11)
    nb_shared_search_net(tree, rngs, b, heads, heading, alive, 0, 400, *with_net, **options, straight=table,
                         prev=np.zeros(len(heads), np.int32))
    _check_tree(tree, 8 * 400)


def test_play_with_the_shared_tree_gives_it_every_workers_iterations(monkeypatch):
    monkeypatch.setenv("MCTS_SHARED", "1")
    monkeypatch.setenv("MCTS_ITERATIONS", "300")
    monkeypatch.setenv("MCTS_THREADS", "4")
    game = TronGame(16, 128, seed=84)
    move = P.play(*game.observation(0))
    forest = P._forest["trees"]
    assert forest[0].shape[:2] == (1, 4 * P.CAPACITY)
    assert forest[1][0, 0] == 4 * 300 and move in ("forward", "left", "right")
    assert "vloss" not in P._shared


def test_the_shared_seat_answers_in_time_by_the_clock(monkeypatch):
    import time
    monkeypatch.setenv("MCTS_SHARED", "1")
    monkeypatch.delenv("MCTS_ITERATIONS", raising=False)
    monkeypatch.setenv("MCTS_THREADS", "4")
    game = TronGame(16, 128, seed=85)
    P.play(*game.observation(0))                                    # first call: allocation
    for _ in range(3):
        game.step({r.index: "forward" for r in game.alive})
        start = time.perf_counter()
        P.play(*game.observation(0))
        assert time.perf_counter() - start < P.LIMIT_S


def test_a_seat_can_share_its_tree_while_another_seat_in_the_process_keeps_a_forest(monkeypatch):
    monkeypatch.delenv("MCTS_SHARED", raising=False)
    monkeypatch.setenv("MCTS_ITERATIONS", "300")
    monkeypatch.setenv("MCTS_THREADS", "4")
    game = TronGame(16, 128, seed=86)
    obs = game.observation(0)
    P._play(*obs, "MCTS_NET", shared=True)
    one = P._forest["trees"]
    assert one[0].shape[:2] == (1, 4 * P.CAPACITY) and one[1][0, 0] == 4 * 300
    P.play(*obs)
    forest = P._forest["trees"]
    assert forest[0].shape[:2] == (4, P.CAPACITY) and np.all(forest[1][:, 0] == 300)
    P._play(*obs, "MCTS_NET", shared=True)
    assert P._forest["trees"][0] is one[0]                           # each shape allocated once, not per call


def test_a_prior_row_another_worker_left_half_written_is_computed_again():
    b, heads, heading, alive = _position(88)
    with_net, options = _search_args()
    _, tree, rngs = _shared(1, 1 << 12, 12)
    tree[5][0, :] = (0.5, -1.0, -1.0)                              # first entry written, the other two not yet
    nb_shared_search_net(tree, rngs, b, heads, heading, alive, 0, 50, *with_net, **options)
    assert np.all(tree[5][0] >= 0) and abs(float(tree[5][0].sum()) - 1.0) < 1e-4
