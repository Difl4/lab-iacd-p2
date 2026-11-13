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
        wall, left, right = (S.wall_ahead(board, heads[0, 0], heads[0, 1], (heading[0] + S.TURN[m]) % 4) for m in range(3))
        ctx, mv, _ = L.decision(7, wall, tuple(int(x) for x in hist[0]), 2, left=left, right=right)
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
        hist, _ = P.history_model(b, heads, heading)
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
    np.savez_compressed(tmp_path / "ladder.npz", table=np.load(path))
    monkeypatch.setenv("MCTS_LADDER_C", str(tmp_path / "ladder.npz"))
    np.testing.assert_array_equal(P.ladder("MCTS_NET_C"), P.ladder("MCTS_NET_B"))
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


def test_the_walls_to_each_side_are_read_in_the_riders_frame():
    """A wall three cells to the rider's right: right side 2 free cells, left side open; a rider whose last turn
    was right reads them swapped (its frame's left is its right)."""
    from tron.encoding import DC, DR, TURN
    board, heads, heading = _open()
    h = (int(heading[0]) + int(TURN[2])) % 4
    board[(heads[0, 0] + DR[h] * 3) % 32, (heads[0, 1] + DC[h] * 3) % 32] = 1
    for side1, frame_sides, expected in ((0, (4, 1), 1), (2, (1, 4), 2)):
        hist = S.new_history(2)
        if side1:
            S.history_step(hist, 0, side1)
        table = np.zeros(S.LADDER_SHAPE)
        table[..., 0] = 1.0
        table[:, :, frame_sides[0], frame_sides[1]] = (0.0, 1.0, 0.0)   # here: the frame's left
        for move in (S.ladder_move, O.nb_ladder_move):
            assert move(board, heads, heading, 0, hist, table, 0.5) == expected


def test_a_ladder_with_side_walls_learns_them_and_one_without_ignores_them():
    near_right = (17, 0.0, 99, 1, 9, 1)            # a wall right beside it on the right
    rows = [_row(7, (0, 0, 0, -1), 1, near_right)] * 80 + [_row(7, (0, 0, 0, -1), 0)] * 80
    with_sides = L.Ladder(rows, alpha=1.0, sides=True)
    ctx_near, _, _ = L.decision(7, 9, (0, 0, 0, -1), 0, left=9, right=1)
    ctx_open, _, _ = L.decision(7, 9, (0, 0, 0, -1), 0)
    assert with_sides.names[1] == L.SIDE_WALLS and len(with_sides.names) == len(L.RUNGS) + 1
    assert with_sides.distributions(ctx_near)[-2][1] > 0.6     # turns away from the wall
    assert with_sides.distributions(ctx_open)[-2][0] > 0.6     # goes straight in the open
    without = L.Ladder(rows, alpha=1.0).table(L.TABLE_RUNGS - 1)
    np.testing.assert_array_equal(without[7, 5, 0, 0], without[7, 5, 4, 4])
    with pytest.raises(ValueError):
        with_sides.table(with_sides.table_rungs)


def test_a_table_is_fitted_on_a_generators_games(tmp_path):
    from agents.mcts.train.generate import generate
    generate(range(3), tmp_path / "games", 1, riders=4, size=24, iterations=10, window=7)
    table, decisions, games = L.fit_folders([tmp_path / "games"])
    assert games == 3 and decisions > 50 and table.shape == S.LADDER_SHAPE
    for mask in (3, 5, 6, 7):
        sums = table[mask].sum(axis=-1)
        np.testing.assert_allclose(sums[sums > 0], 1.0)
        assert (sums > 0).all()
    with pytest.raises(ValueError):
        L.fit_folders([tmp_path / "nothing"])


def test_the_wall_blind_table_reads_every_wall_as_open_road():
    table = _random_table(np.random.default_rng(6))
    blind = L.wall_blind(table)
    np.testing.assert_array_equal(blind[7, 2, 0, 3], table[7, 5, 4, 4])         # straight free: all walls open
    np.testing.assert_array_equal(blind[6, 0, 1, 2], table[6, 0, 4, 4])         # straight blocked: that stays
    assert not np.array_equal(blind, table)


def test_a_riders_shift_reweights_its_draws_in_the_tables_frame_and_the_twins_agree():
    rng = np.random.default_rng(6)
    checked = forced = 0
    for board, heads, heading, alive, _ in _positions(30, seed=7):
        table, hist = _random_table(rng), _random_history(rng, len(alive))
        shift = rng.uniform(0.2, 5.0, size=(len(alive), 3))
        ones = np.ones((len(alive), 3))
        towards = np.tile([1e-9, 1e9, 1e-9], (len(alive), 1))     # the table's move 1: the side of the last turn
        for i in np.flatnonzero(alive):
            for u in rng.random(4):
                a = S.ladder_move(board, heads, heading, i, hist, table, u, shift)
                assert a == O.nb_ladder_move(board, heads, heading, i, hist, table, u, shift)
                assert S.ladder_move(board, heads, heading, i, hist, table, u, ones) == \
                    S.ladder_move(board, heads, heading, i, hist, table, u)
                checked += a >= 0
                side = 2 if hist[i, S.SIDE1] == 2 else 1
                h = (heading[i] + S.TURN[side]) % 4
                n = board.shape[0]
                if a >= 0 and board[(heads[i, 0] + S.DR[h]) % n, (heads[i, 1] + S.DC[h]) % n] == 0:
                    assert S.ladder_move(board, heads, heading, i, hist, table, u, towards) == side
                    forced += 1
    assert checked >= 200 and forced >= 60, (checked, forced)


def test_each_opponent_is_counted_against_the_tables_prediction_where_it_had_a_choice():
    from agents.mcts import play as P
    board, heads, heading = _open()
    table = np.zeros(S.LADDER_SHAPE)
    table[..., :] = (0.5, 0.25, 0.25)
    last = dict(board=board.copy(), heads=heads.copy(), heading=heading.copy(), hist=S.new_history(2),
                obs=np.zeros((2, 3)), exp=np.zeros((2, 3)))
    turned = heading.copy()
    turned[1] = (heading[1] + S.TURN[1]) % 4                  # rider 1 turned left
    moved = heads.copy()
    moved[1] = ((heads[1, 0] + S.DR[turned[1]]) % 32, (heads[1, 1] + S.DC[turned[1]]) % 32)
    moved[0] = ((heads[0, 0] + S.DR[heading[0]]) % 32, (heads[0, 1] + S.DC[heading[0]]) % 32)
    obs, exp = P.ladder_counts(last, moved, turned, table)
    np.testing.assert_allclose(obs[1], (0, 1, 0))
    np.testing.assert_allclose(exp[1], (0.5, 0.25, 0.25))
    shift = P.ladder_shift(obs, exp, 5.0)
    assert shift[1, 1] > 1 > shift[1, 0] and shift[1, 1] > shift[1, 2]
    np.testing.assert_allclose(shift[1], (5 / 5.5, 6 / 5.25, 5 / 5.25))
    sealed = last["board"].copy()                                # rider 1 boxed in alone: not counted
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if max(abs(dr), abs(dc)) == 2:
                sealed[(heads[1, 0] + dr) % 32, (heads[1, 1] + dc) % 32] = 1
    obs, exp = P.ladder_counts(dict(last, board=sealed), moved, turned, table)
    assert obs[1].sum() == 0 and exp[1].sum() == 0


def test_an_entry_counting_against_its_history_table_searches_with_the_shift_and_compiles_nothing(monkeypatch,
                                                                                                    tmp_path):
    import importlib
    from agents.mcts import play as P
    if not hasattr(P.search_net, "signatures"):
        return
    path = tmp_path / "ladder.npz"
    np.savez_compressed(path, table=_random_table(np.random.default_rng(8)))
    monkeypatch.setenv("MCTS_NET_B", "agents/mcts/weights/net0.npz")
    monkeypatch.setenv("MCTS_LADDER_B", str(path))
    monkeypatch.setenv("MCTS_LADDER_COUNT_B", "5")
    monkeypatch.setenv("MCTS_ITERATIONS", "20")
    P = importlib.reload(P)
    assert P.ladder_count("MCTS_NET_B") == 5.0 and P.ladder_count() is None
    seen = []
    real = P.search_net

    def spy(*a, **k):
        seen.append(k.get("shift"))
        return real(*a, **k)
    game = TronGame(4, 64, seed=2)
    dispatchers = {n: f for n, f in list(vars(O).items()) + list(vars(P).items()) if hasattr(f, "signatures")}
    before = {n: len(f.signatures) for n, f in dispatchers.items()}
    monkeypatch.setattr(P, "search_net", spy)
    for _ in range(4):
        P.play_b(*game.observation(0))
        game.step({r.index: "forward" for r in game.alive})
    assert {n: len(f.signatures) for n, f in dispatchers.items()} == before
    assert all(s is not None and s.shape == (4, 3) for s in seen)
    assert next(iter(P._seats.values()))["obs"][1:].sum() >= 3 * 2           # every opponent went straight, counted
    assert (seen[-1][1:, 0] > seen[-1][1:, 1]).all()
