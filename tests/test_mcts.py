"""agents/mcts: the search can be cut into pieces, never walks into a trail, and keeps its time budget."""

import time

import numpy as np
import pytest

from agents.mcts import optimized as O
from agents.mcts import standard as S
from tron.encoding import DC, DR, TURN, from_game, from_protocol
from tron.engine import TronGame


@pytest.fixture(autouse=True)
def plain_search(monkeypatch):
    """These tests watch the plain search's clock, chunks and reuse; play()'s default net would route around it."""
    monkeypatch.setenv("MCTS_NET", "")
    from agents.mcts import play as P
    P.warm(with_net=False)            # compiled before any clock starts, as the import does for the default


def positions(count, seed):
    rng = np.random.default_rng(seed)
    out = []
    for g in range(count):
        game = TronGame(int(rng.integers(2, 6)), int(rng.choice([10, 16])), seed=seed + g)
        for _ in range(int(rng.integers(0, 20))):
            if game.over:
                break
            game.step({r.index: ("forward", "left", "right")[int(rng.integers(0, 3))] for r in game.alive})
        if not game.over:
            out.append(from_game(game))
    return out


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_search_in_pieces_equals_one_search(twin):
    """play() runs the search in chunks between clock checks; the chunks must not change the result."""
    new_tree, search = (S.new_tree, S.search) if twin == "standard" else (O.new_tree, O.nb_search)
    for board, heads, heading, alive, _ in positions(20, seed=4):
        me = int(np.flatnonzero(alive)[0])
        whole, pieces = new_tree(512, seed=99), new_tree(512, seed=99)
        search(whole, board, heads, heading, alive, me, 60)
        for _ in range(4):
            search(pieces, board, heads, heading, alive, me, 15)
        for a, b in zip(whole, pieces):
            np.testing.assert_array_equal(a, b)


def test_never_enters_a_trail_when_a_free_move_exists():
    for board, heads, heading, alive, _ in positions(150, seed=5):
        me = int(np.flatnonzero(alive)[0])
        n = board.shape[0]
        free = [m for m in range(3) if board[(heads[me, 0] + DR[(heading[me] + TURN[m]) % 4]) % n,
                                             (heads[me, 1] + DC[(heading[me] + TURN[m]) % 4]) % n] == 0]
        move = O.nb_policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), me, 0.5)
        if free:
            assert move in free


def test_the_tree_never_outgrows_its_capacity():
    board, heads, heading, alive, _ = positions(1, seed=6)[0]
    tree = O.new_tree(16, seed=1)
    O.nb_search(tree, board, heads, heading, alive, int(np.flatnonzero(alive)[0]), 500)
    assert tree[O.META][O.NODES] == 16 and tree[O.META][O.ITERATIONS] == 500


def test_play_keeps_its_budget_on_the_tournament_board(monkeypatch):
    monkeypatch.setenv("MCTS_BUDGET_S", "0.2")
    from agents.mcts.play import play
    game = TronGame(n_riders=14, size=128, seed=0)
    for _ in range(30):
        game.step({r.index: "forward" for r in game.alive})
    worst = 0.0
    for index in (0, 7):
        start = time.perf_counter()
        move = play(*game.observation(index))
        worst = max(worst, time.perf_counter() - start)
        assert move in ("forward", "left", "right")
    assert worst < 0.2 + 0.05


def test_the_protocol_encoding_feeds_the_search():
    game = TronGame(n_riders=3, size=16, seed=2)
    board, heads, heading, alive = from_protocol(*game.observation(0))
    tree = O.new_tree(256, seed=3)
    O.nb_search(tree, board, heads, heading, alive, 0, 100)
    assert O.nb_best_move(tree) in (0, 1, 2) and tree[O.META][O.ITERATIONS] == 100


def sealed_position():
    """Rider 0 in a 4 x 6 box of free cells, rider 1 outside it on an open board."""
    board = np.zeros((16, 16), np.uint8)
    board[1:7, 1:9] = 1
    board[2:6, 2:8] = 0
    heads = np.array([[2, 2], [12, 12]], np.int32)
    board[2, 2] = board[12, 12] = 1
    return board, heads, np.array([1, 0], np.int8), np.ones(2, np.bool_)


def test_an_isolated_rider_plays_the_fill_move(monkeypatch):
    from tron.optimized.fill import nb_fill_move
    from tron.standard.fill import fill_move
    board, heads, heading, alive = sealed_position()
    want = fill_move(board.copy(), heads, heading, 0)
    assert want == nb_fill_move(board.copy(), heads, heading, 0)
    assert S.policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), 0, 0.3) == want
    assert O.nb_policy(board.copy(), heads.copy(), heading.copy(), alive.copy(), 0, 0.3) == want
    monkeypatch.setenv("MCTS_BUDGET_S", "0.05")
    from agents.mcts import play as P
    from tron.engine import DIRECTIONS
    calls = []
    monkeypatch.setattr(P, "search", lambda *a: calls.append(a))
    move = P.play(board.copy(), (2, 2, DIRECTIONS[1]), [(12, 12, DIRECTIONS[0])])
    assert move == ("forward", "left", "right")[want] and not calls      # no search at all


def test_the_endgame_can_be_switched_off_for_ablations(monkeypatch):
    monkeypatch.setenv("MCTS_BUDGET_S", "0.05")
    monkeypatch.setenv("MCTS_ENDGAME", "0")
    from agents.mcts import play as P
    from tron.engine import DIRECTIONS
    calls = []
    real = P.search
    monkeypatch.setattr(P, "search", lambda *a: (calls.append(1), real(*a)))
    board, _, _, _ = sealed_position()
    assert P.play(board, (2, 2, DIRECTIONS[1]), [(12, 12, DIRECTIONS[0])]) in ("forward", "left", "right")
    assert calls


def test_chunks_shrink_toward_the_deadline(monkeypatch):
    """Each launch of the parallel search costs ~0.4 ms (TBB): few chunks, each sized to the time left,
    none taking more than half of it (a fixed-size chunk once overshot a 0.9 s budget by 132 ms)."""
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_BUDGET_S", "0.3")
    monkeypatch.setenv("MCTS_THREADS", "4")
    chunks = []
    real = P.search
    def timed(*a):
        t = time.perf_counter()
        real(*a)
        chunks.append((t, time.perf_counter()))
    monkeypatch.setattr(P, "search", timed)
    game = TronGame(n_riders=4, size=64, seed=3)
    start = time.perf_counter()
    P.play(*game.observation(0))
    deadline = start + 0.3
    assert 3 < len(chunks) <= 60   # ~ log(budget / iteration time): 25-32 before the faster fill (2026-11-09), 30-37 and
                                   # once 48 after it; fixed chunks of 16 iterations made hundreds
    for t0, t1 in chunks[1:]:                  # the first is the MIN_ITERATIONS probe of the rate
        assert t1 - t0 <= 0.5 * (deadline - t0) + 0.002


def test_everything_play_calls_is_compiled_at_import():
    """A function first compiled inside play() costs seconds: the endgame fill once did (7 incidents in 96 games)."""
    from agents.mcts import play as P
    for f in (P.search, P.best_move, P.endgame_move, P.policy, P.reroot, P.leaf_value, P.sync_roots, P.search_net):
        if hasattr(f, "signatures"):
            assert f.signatures, f"{f.__name__} compiles on its first call, inside play()"


def test_the_forest_is_allocated_at_import():
    """2^17 nodes x 16 trees is ~57 MB: allocated inside the first play() it cost 34 ms of a move."""
    import importlib
    from agents.mcts import play as P
    P = importlib.reload(P)
    forest = P._forest["trees"]
    assert forest is not None and forest[0].shape[:2] == (P.threads(), P.CAPACITY)


def test_the_budget_adapts_to_how_late_this_machine_runs(monkeypatch):
    """Without MCTS_BUDGET_S the budget is the limit minus a reserve minus twice the worst lateness seen."""
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_BUDGET_S", raising=False)
    monkeypatch.setitem(P._late, "worst", 0.0)
    assert P.budget() == pytest.approx(P.LIMIT_S - P.reserve())
    monkeypatch.setitem(P._late, "worst", 0.1)
    assert P.budget() == pytest.approx(P.LIMIT_S - P.reserve() - 0.2)
    monkeypatch.setenv("MCTS_BUDGET_S", "0.3")
    assert P.budget() == 0.3                                     # pinned, for evaluations


def test_a_late_move_shortens_the_next_ones(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.setitem(P._late, "worst", 0.0)
    monkeypatch.setenv("MCTS_BUDGET_S", "0.02")
    real = P.search
    calls = []

    def slow(*a):                      # a machine where one chunk takes far longer than the ones before
        real(*a)
        calls.append(1)
        if len(calls) == 2:
            time.sleep(0.05)
    monkeypatch.setattr(P, "search", slow)
    game = TronGame(n_riders=4, size=64, seed=3)
    P.play(*game.observation(0))
    assert P._late["worst"] > 0.02
    monkeypatch.delenv("MCTS_BUDGET_S")
    assert P.budget() < P.LIMIT_S - P.reserve() - 0.04


def test_on_time_the_budget_keeps_the_fixed_reserve(monkeypatch):
    """The margin is measured on the machine (lateness) on top of a fixed reserve for what play() cannot see: the
    harness's clock around our call. Measured on the organiser's machine (9 Nov, 6 teams): with a 20 ms reserve our
    moves reached 981.3 ms on their clock, 18.7 ms under the limit. The reserve is 50 ms: 3% fewer iterations."""
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_BUDGET_S", raising=False)
    monkeypatch.delenv("MCTS_RESERVE_S", raising=False)
    monkeypatch.setitem(P._late, "worst", 0.0)
    assert P.budget() == pytest.approx(P.LIMIT_S - 0.05)
    assert P.budget() <= P.LIMIT_S - 0.05 + 1e-9                 # the same 50 ms under 1.5 s as under 1 s


def subtree(tree, node):
    """(visits, value, children) of `node`, recursively: the shape and statistics a re-root must keep."""
    child, visits, value = tree[0], tree[1], tree[2]
    return (int(visits[node]), float(value[node]),
            tuple(None if child[node, a] < 0 else subtree(tree, child[node, a]) for a in range(3)))


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_reroot_keeps_the_played_moves_subtree(twin):
    new_tree, search, reroot = (S.new_tree, S.search, S.reroot) if twin == "standard" else \
        (O.new_tree, O.nb_search, O.nb_reroot)
    for board, heads, heading, alive, _ in positions(10, seed=11):
        me = int(np.flatnonzero(alive)[0])
        tree = new_tree(600, seed=5)
        search(tree, board, heads, heading, alive, me, 200)
        for a in range(3):
            if tree[0][0, a] >= 0:
                break
        want = subtree(tree, tree[0][0, a])
        size = sum(1 for _ in _nodes(tree, tree[0][0, a]))
        reroot(tree, a)
        assert subtree(tree, 0) == want
        assert tree[O.META][O.NODES] == size
        assert (tree[0][size:] == -1).all() and (tree[1][size:] == 0).all()


def _nodes(tree, node):
    yield node
    for a in range(3):
        if tree[0][node, a] >= 0:
            yield from _nodes(tree, tree[0][node, a])


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_reroot_on_a_move_never_tried_starts_fresh(twin):
    new_tree, reroot = (S.new_tree, S.reroot) if twin == "standard" else (O.new_tree, O.nb_reroot)
    tree = new_tree(16, seed=1)
    reroot(tree, 2)
    assert tree[O.META][O.NODES] == 1 and tree[1][0] == 0 and (tree[0] == -1).all()


def test_reroot_twins_agree():
    for board, heads, heading, alive, _ in positions(10, seed=12):
        me = int(np.flatnonzero(alive)[0])
        a_tree, b_tree = S.new_tree(600, seed=6), O.new_tree(600, seed=6)
        S.search(a_tree, board, heads, heading, alive, me, 150)
        O.nb_search(b_tree, board, heads, heading, alive, me, 150)
        move = int(S.best_move(a_tree))
        S.reroot(a_tree, move)
        O.nb_reroot(b_tree, move)
        S.search(a_tree, board, heads, heading, alive, me, 50)
        O.nb_search(b_tree, board, heads, heading, alive, me, 50)
        for x, y in zip(a_tree, b_tree):
            np.testing.assert_array_equal(x, y)


def _root_visits_at_second_move(monkeypatch, reuse, same_game=True):
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_BUDGET_S", "0.05")
    if reuse is None:
        monkeypatch.delenv("MCTS_REUSE", raising=False)
    else:
        monkeypatch.setenv("MCTS_REUSE", reuse)
    monkeypatch.setitem(P._reuse, "tree", None)
    game = TronGame(n_riders=3, size=48, seed=21)
    first = P.play(*game.observation(0))
    if same_game:
        game.step({0: first, 1: "forward", 2: "forward"})
    else:
        game = TronGame(n_riders=3, size=48, seed=22)
    seen = []
    real = P.search
    monkeypatch.setattr(P, "search", lambda tree, *a: (seen.append(int(tree[1][:, 0].sum())), real(tree, *a)))
    P.play(*game.observation(0))
    return seen[0]


def test_play_reuses_the_tree_on_the_next_move(monkeypatch):
    assert _root_visits_at_second_move(monkeypatch, "1") > 0


def test_reuse_is_off_unless_asked(monkeypatch):
    """Off by default: with random opponents it did not help (agents/mcts/README.md)."""
    assert _root_visits_at_second_move(monkeypatch, None) == 0


def test_play_starts_fresh_when_reuse_is_off_or_the_game_changed(monkeypatch):
    assert _root_visits_at_second_move(monkeypatch, "0") == 0
    assert _root_visits_at_second_move(monkeypatch, "1", same_game=False) == 0


def test_iterations_can_be_pinned_for_evaluations(monkeypatch):
    """MCTS_ITERATIONS replaces the clock: the same search on any machine, whatever else is running."""
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_ITERATIONS", "137")
    monkeypatch.setenv("MCTS_REUSE", "0")
    monkeypatch.setenv("MCTS_BUDGET_S", "0.001")          # the clock alone would stop after 3
    monkeypatch.setenv("MCTS_THREADS", "3")
    game = TronGame(n_riders=4, size=64, seed=3)
    P.play(*game.observation(0))
    np.testing.assert_array_equal(P._reuse["tree"][1][:, 0], [137, 137, 137])   # per tree


def test_play_takes_the_tournaments_int64_board(monkeypatch):
    """The tournament passes board as int64 (0 free, 1 occupied); the engine here passes int8."""
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.delenv("MCTS_REUSE", raising=False)
    game = TronGame(n_riders=17, size=128, seed=4)
    from agents.greedy_space.play import play as greedy
    for _ in range(30):
        game.step({r.index: greedy(*game.observation(r.index)) for r in game.alive})
    assert game.riders[0].alive
    board, position, heads = game.observation(0)
    assert P.play(board.astype(np.int64), position, heads) == P.play(board, position, heads)


FOREST = [(S.new_forest, S.forest_search, S.forest_best_move, S.new_tree, S.search),
          (O.new_forest, O.nb_forest_search, O.nb_forest_best_move, O.new_tree, O.nb_search)]


@pytest.mark.parametrize("twin", [0, 1], ids=["standard", "optimized"])
def test_a_forest_is_independent_trees(twin):
    """Root parallelism: tree p of a forest searched in parallel equals that tree searched alone."""
    new_forest, forest_search, _, new_tree, search = FOREST[twin]
    for board, heads, heading, alive, _ in positions(8, seed=6):
        me = int(np.flatnonzero(alive)[0])
        forest = new_forest(3, 256, seed=7)
        forest_search(forest, board, heads, heading, alive, me, 40)
        for p in range(3):
            alone = new_tree(256, S.tree_seed(7, p))
            search(alone, board, heads, heading, alive, me, 40)
            for a, f in zip(alone, forest):
                np.testing.assert_array_equal(a, f[p])


def test_forest_twins_agree():
    for board, heads, heading, alive, _ in positions(8, seed=8):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_forest(4, 256, seed=3), O.new_forest(4, 256, seed=3)
        S.forest_search(a, board, heads, heading, alive, me, 30)
        O.nb_forest_search(b, board, heads, heading, alive, me, 30)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        assert S.forest_best_move(a) == O.nb_forest_best_move(b)


@pytest.mark.parametrize("twin", [0, 1], ids=["standard", "optimized"])
def test_the_forest_plays_the_move_with_most_visits_in_total(twin):
    """Tree 0 prefers move 0 by a little, tree 1 prefers move 2 by a lot: the sum says 2."""
    new_forest, _, forest_best_move, _, _ = FOREST[twin]
    child, visits, value, meta = (forest := new_forest(2, 8, seed=0))[:4]
    child[:, 0, :] = [1, 2, 3]
    meta[:, 0] = 4
    visits[0, 1:4] = [10, 0, 9]
    visits[1, 1:4] = [1, 0, 20]
    value[:, 1:4] = 0.5 * visits[:, 1:4]
    assert forest_best_move(forest) == 2


@pytest.mark.parametrize("twin", ["standard", "optimized"])
def test_a_cleared_forest_is_a_new_forest(twin):
    """play() allocates the forest once and clears what a move used (2^17 nodes x 8 trees is ~28 MB)."""
    new_forest, search, clear = ((S.new_forest, S.forest_search, S.clear_forest) if twin == "standard"
                                 else (O.new_forest, O.nb_forest_search, O.clear_forest))
    reroot = S.forest_reroot if twin == "standard" else O.nb_forest_reroot
    board, heads, heading, alive, _ = positions(20, seed=4)[0]
    me = int(np.flatnonzero(alive)[0])
    used = new_forest(3, 256, seed=1)
    search(used, board, heads, heading, alive, me, 50)
    reroot(used, 1)
    search(used, board, heads, heading, alive, me, 20)
    assert (used[3][:, 0] > 1).all()                   # nodes in use, so the clearing is exercised
    clear(used, 5)
    for a, b in zip(used, new_forest(3, 256, seed=5)):
        np.testing.assert_array_equal(a, b)


def test_cheap_first_iterations_do_not_size_a_chunk_that_overshoots(monkeypatch):
    """Iterations that end in our death skip the territory fill (~130 us): a search whose first chunks
    were all deaths once sized a chunk that overshot by 650 ms. The rate never goes below one fill."""
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_BUDGET_S", "0.2")
    monkeypatch.setenv("MCTS_THREADS", "1")
    fill_s = 0.002
    real_leaf = P.leaf_value
    def slow_leaf(*a):
        time.sleep(fill_s)
        return real_leaf(*a)
    calls = []
    def search(tree, *a):                       # free for 3 calls, then one fill per iteration
        calls.append(a[-1])
        if len(calls) > 3:
            time.sleep(fill_s * a[-1])
    monkeypatch.setattr(P, "leaf_value", slow_leaf)
    monkeypatch.setattr(P, "search", search)
    game = TronGame(n_riders=4, size=64, seed=3)
    start = time.perf_counter()
    P.play(*game.observation(0))
    assert time.perf_counter() - start <= 0.2 + 0.01


SYNC = [(S.new_forest, S.forest_search, S.sync_roots), (O.new_forest, O.nb_forest_search, O.nb_sync_roots)]


@pytest.mark.parametrize("twin", [0, 1], ids=["standard", "optimized"])
def test_a_sync_gives_every_tree_the_pooled_root(twin):
    """Checkpoint sync: each tree's root children get the forest's mean visits and value per move."""
    new_forest, search, sync = SYNC[twin]
    board, heads, heading, alive, _ = positions(20, seed=4)[0]
    me = int(np.flatnonzero(alive)[0])
    forest = new_forest(4, 512, seed=2)
    search(forest, board, heads, heading, alive, me, 60)
    child, visits, value = forest[:3]
    before = [(sum(visits[p, child[p, 0, a]] for p in range(4) if child[p, 0, a] >= 0),
               sum(value[p, child[p, 0, a]] for p in range(4) if child[p, 0, a] >= 0)) for a in range(3)]
    sync(forest)
    for a in range(3):
        n = [visits[p, child[p, 0, a]] for p in range(4)]
        w = [value[p, child[p, 0, a]] for p in range(4)]
        assert len(set(n)) == 1 and n[0] == before[a][0] // 4
        np.testing.assert_allclose(w, before[a][1] / before[a][0] * n[0])
    for p in range(4):
        assert visits[p, 0] == sum(visits[p, child[p, 0, a]] for a in range(3))


def test_sync_twins_agree():
    for board, heads, heading, alive, _ in positions(6, seed=10):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_forest(3, 256, seed=4), O.new_forest(3, 256, seed=4)
        for _ in range(3):
            S.forest_search(a, board, heads, heading, alive, me, 20)
            O.nb_forest_search(b, board, heads, heading, alive, me, 20)
            S.sync_roots(a)
            O.nb_sync_roots(b)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_pinned_iterations_sync_at_checkpoints_only_when_asked(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.setenv("MCTS_ITERATIONS", "160")
    monkeypatch.setenv("MCTS_THREADS", "3")
    monkeypatch.delenv("MCTS_REUSE", raising=False)
    syncs = []
    real = P.sync_roots
    monkeypatch.setattr(P, "sync_roots", lambda f: (syncs.append(1), real(f)))
    game = TronGame(n_riders=4, size=64, seed=3)
    monkeypatch.delenv("MCTS_SYNC", raising=False)
    P.play(*game.observation(0))
    assert syncs == []
    monkeypatch.setenv("MCTS_SYNC", "1")
    P.play(*game.observation(0))
    assert len(syncs) == P.SYNC_CHECKPOINTS - 1
