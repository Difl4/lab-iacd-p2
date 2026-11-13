"""The history table: riders' histories as the search carries them, the fit reading the same context the search
reads, and the two twins drawing the same moves (agents/mcts/train/ladder.py, standard.ladder_move)."""

import numpy as np
import pytest

from agents.mcts import optimized as O
from agents.mcts import standard as S
from agents.mcts.train import ladder as L
from tron.encoding import from_game
from tron.engine import TronGame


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


def _random_history(rng, riders):
    hist = S.new_history(riders)
    for i in range(riders):
        for m in rng.choice(3, size=int(rng.integers(0, 30)), p=(0.7, 0.15, 0.15)):
            S.history_step(hist, i, int(m))
    return hist


def _random_table(rng):
    return rng.dirichlet((1.0, 1.0, 1.0), size=S.LADDER_SHAPE[:-1])


def _open(size=32):
    board = np.zeros((size, size), np.uint8)
    heads = np.array([[16, 16], [4, 4]], np.int32)
    heading = np.array([0, 0], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    return board, heads, heading


def test_a_history_holds_the_run_and_the_last_two_turns():
    hist = S.new_history(1)
    for m in (0, 0, 1, 0, 0, 0, 1, 0):
        S.history_step(hist, 0, m)
    assert tuple(hist[0]) == (1, 1, 1, 3)          # one straight since; left, left; three straights between
    hist = S.new_history(1)
    S.history_step(hist, 0, 2)
    assert tuple(hist[0]) == (0, 2, 0, -1)         # the first turn has no run before it
    rng = np.random.default_rng(0)
    a, b = S.new_history(4), S.new_history(4)
    for _ in range(300):
        i, m = int(rng.integers(0, 4)), int(rng.integers(0, 3))
        S.history_step(a, i, m)
        O.nb_history_step(b, i, m)
    np.testing.assert_array_equal(a, b)


def test_a_rider_whose_last_turn_was_right_reads_the_table_mirrored():
    board, heads, heading = _open()
    table = np.zeros(S.LADDER_SHAPE)
    table[..., 1] = 1.0                            # the table's left: the side of the last turn
    for side, expected in ((0, 1), (1, 1), (2, 2)):
        hist = S.new_history(2)
        if side:
            S.history_step(hist, 0, side)
        for move in (S.ladder_move, O.nb_ladder_move):
            assert [move(board, heads, heading, 0, hist, table, u) for u in (0.01, 0.5, 0.99)] == [expected] * 3


def test_the_fit_and_the_search_read_the_same_context():
    """Mass on one context only: the search's draw lands there exactly when the fit's `decision` names it."""
    rng = np.random.default_rng(1)
    board, heads, heading = _open()
    checked = 0
    for _ in range(200):
        hist = _random_history(rng, 2)
        wall = S.wall_ahead(board, heads[0, 0], heads[0, 1], heading[0])
        ctx, mv, _ = L.decision(7, wall, tuple(int(x) for x in hist[0]), 2)
        table = np.zeros(S.LADDER_SHAPE)
        table[..., 0] = 1.0                        # everywhere else: straight
        table[ctx] = (0.0, 0.0, 0.0)
        table[ctx + (mv,)] = 1.0                   # here: the table's move that is the rider's right
        for move in (S.ladder_move, O.nb_ladder_move):
            assert move(board, heads, heading, 0, hist, table, 0.5) == 2
        checked += 1
    assert checked == 200


def test_the_twins_draw_the_same_moves():
    rng = np.random.default_rng(2)
    drawn = 0
    for board, heads, heading, alive, _ in _positions(30, seed=3):
        table, hist = _random_table(rng), _random_history(rng, len(alive))
        for i in np.flatnonzero(alive):
            for u in rng.random(5):
                a = S.ladder_move(board, heads, heading, i, hist, table, u)
                assert a == O.nb_ladder_move(board, heads, heading, i, hist, table, u)
                drawn += a >= 0
    assert drawn >= 300


def test_the_twins_search_alike_with_the_table_and_it_changes_the_search():
    rng = np.random.default_rng(4)
    crop, w = S.load_net("agents/mcts/weights/net1.npz")
    looked = 0
    for board, heads, heading, alive, _ in _positions(20, seed=8):
        me = int(np.flatnonzero(alive)[0])
        table, hist = _random_table(rng), _random_history(rng, len(alive))
        a, b, c = (S.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8), O.new_forest(2, 512, seed=8))
        S.forest_search_net(a, board, heads, heading, alive, me, 60, w, crop, 1.0, 0, ladder=table, hist=hist)
        O.nb_forest_search_net(b, board, heads, heading, alive, me, 60, w, crop, 1.0, 0, ladder=table, hist=hist)
        O.nb_forest_search_net(c, board, heads, heading, alive, me, 60, w, crop, 1.0, 0)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5)
        assert not np.array_equal(b[2], c[2])
        looked += 1
    assert looked >= 8


def _row(mask, hist_row, move, situation=(17, 0.0, 99, 1, 9, 9)):
    return ("g", mask, 9, hist_row, move, 0, situation)


def test_rungs_without_the_side_are_symmetric_and_the_sided_ones_learn_boxes():
    after_left = (0, 1, 0, -1)                     # just turned left, once
    after_right = (0, 2, 0, -1)
    rows = [_row(7, after_left, 1)] * 90 + [_row(7, after_left, 2)] * 10 \
        + [_row(7, after_right, 2)] * 90 + [_row(7, after_right, 1)] * 10
    ladder = L.Ladder(rows, alpha=1.0)
    ctx, _, _ = L.decision(7, 9, after_left, 0)
    probs = ladder.distributions(ctx)
    for r in range(L.SIDED):
        assert probs[r][1] == pytest.approx(probs[r][2])
    assert probs[L.SIDED][1] > 0.8                 # the same side again
    for rung in range(L.TABLE_RUNGS):
        assert ladder.table(rung)[ctx] == pytest.approx(probs[rung])
    with pytest.raises(ValueError):
        ladder.table(L.TABLE_RUNGS)


def test_a_context_never_seen_takes_the_rung_below():
    ladder = L.Ladder([_row(7, (3, 1, 1, 3), 0)] * 50, alpha=10.0)
    ctx, _, _ = L.decision(7, 9, (3, 2, 1, 5), 0)  # another gap: unseen at the finest rung
    probs = ladder.distributions(ctx)
    assert probs[5] == pytest.approx(probs[4])


def test_each_opponents_history_is_the_moves_it_really_made():
    from agents.mcts import play as P
    from tests.test_mcts_net import _driven, _zigzag
    P._seats.clear()
    calls = _driven(5, 30, 4, _zigzag)
    assert len(calls) == 30
    truth = {i: S.new_history(1) for i in range(5)}
    turned = 0
    for b, heads, heading, order, moves in calls:
        hist = P.history_model(b, heads, heading)
        for k in range(1, len(order)):
            np.testing.assert_array_equal(hist[k], truth[order[k]][0])
        turned += int((hist[1:, S.SIDE2] != 0).sum())
        for i, name in moves.items():
            S.history_step(truth[i], 0, ("forward", "left", "right").index(name))
    assert turned >= 40                                  # two turns seen per rider: the sides were followed


def test_an_entry_with_a_history_table_searches_with_it_and_compiles_nothing_in_play(monkeypatch, tmp_path):
    import importlib
    from agents.mcts import play as P
    if not hasattr(P.search_net, "signatures"):
        return
    path = tmp_path / "ladder.npy"
    np.save(path, _random_table(np.random.default_rng(5)))
    monkeypatch.setenv("MCTS_NET_B", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_LADDER_B", str(path))
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    P = importlib.reload(P)
    assert P.ladder("MCTS_NET_B").shape == S.LADDER_SHAPE and P.ladder() is None
    game = TronGame(4, 64, seed=2)
    dispatchers = {n: f for n, f in list(vars(O).items()) + list(vars(P).items()) if hasattr(f, "signatures")}
    before = {n: len(f.signatures) for n, f in dispatchers.items()}
    for _ in range(3):
        P.play_b(*game.observation(0))
        game.step({r.index: "forward" for r in game.alive})
    assert next(iter(P._seats.values()))["hist"][1:, S.RUN].min() >= 2   # followed from call to call
    assert {n: len(f.signatures) for n, f in dispatchers.items()} == before
    np.save(path, np.zeros((2, 2)))
    P._ladders.clear()
    with pytest.raises(ValueError):
        P.ladder("MCTS_NET_B")
