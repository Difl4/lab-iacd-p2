"""agents/mcts: the hostile opponents (MCTS_HOSTILE) and the rollout past the tree (MCTS_ROLLOUT). Off, the search is
the one before them; on, the twins build the same trees; each piece does what it says; play() answers in time."""

import time

import numpy as np
import pytest

from agents.mcts import optimized as O
from agents.mcts import standard as S
from tests.test_mcts_life import positions

from tron.engine import MOVE_LIMIT_S, TronGame


def test_off_is_the_search_before_them():
    """hostile_k = 0, hostile_p = 0 and rollout = 0 draw no random number more: the same tree as leaving them out."""
    for board, heads, heading, alive, _ in positions(8, seed=11, turns=20):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_tree(256, 3), S.new_tree(256, 3)
        S.search(a, board, heads, heading, alive, me, 40)
        S.search(b, board, heads, heading, alive, me, 40, S.LEAF_TERRITORY, 2, 0.0, 0)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("hostile_k, hostile_p, rollout, leaf", [
    (1, 0.5, 0, S.LEAF_TERRITORY),
    (2, 1.0, 0, S.LEAF_LIFE),
    (0, 0.0, 6, S.LEAF_TERRITORY),
    (1, 0.7, 10, S.LEAF_LIFE),
])
def test_the_twins_build_the_same_trees(hostile_k, hostile_p, rollout, leaf):
    for board, heads, heading, alive, _ in positions(10, seed=12, turns=25):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_forest(2, 256, seed=7), O.new_forest(2, 256, seed=7)
        S.forest_search(a, board, heads, heading, alive, me, 40, leaf, hostile_k, hostile_p, rollout)
        O.nb_forest_search(b, board, heads, heading, alive, me, 40, leaf, hostile_k, hostile_p, rollout)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_the_twins_agree_with_a_table_and_the_new_options():
    """The tournament's opponent model (a straight-on table) under the hostile riders and the rollout."""
    table = S.straight_table(0.8)
    for board, heads, heading, alive, _ in positions(8, seed=13, turns=25):
        me = int(np.flatnonzero(alive)[0])
        prev = np.zeros(len(alive), np.int32)
        a, b = S.new_tree(256, 4), O.new_tree(256, 4)
        S.search_net(a, board, heads, heading, alive, me, 40, None, 0, 0.0, 0, table, prev, hostile_k=1,
                     hostile_p=0.6, rollout=8)
        O.nb_search_net(b, board, heads, heading, alive, me, 40, O._no_weights(), 0, 0.0, 0, None, table, prev,
                        hostile_k=1, hostile_p=0.6, rollout=8)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_a_hostile_rider_closes_on_our_head():
    """Rider 1 heads north, two columns to our right: left (west) brings it closest to us."""
    board = np.zeros((16, 16), np.uint8)
    heads = np.array([[8, 4], [8, 6]], np.int32)
    heading = np.array([0, 0], np.int8)                     # both north
    alive = np.ones(2, np.bool_)
    board[heads[:, 0], heads[:, 1]] = 1
    for twin in (S.hostile_moves, O.nb_hostile_moves):
        moves = np.zeros(2, np.int32)
        twin(board, heads, heading, alive, 0, np.array([1], np.uint64), moves, np.array([False, True]), 1.0)
        assert moves[1] == 1                                 # left
        moves[:] = 0
        twin(board, heads, heading, alive, 0, np.array([1], np.uint64), moves, np.array([False, False]), 1.0)
        assert moves[1] == 0                                 # not hostile: its sampled move stays


def test_the_rollout_move_avoids_a_dead_end():
    """Forward leads into a cell walled on its three other sides; left and right are open."""
    board = np.zeros((8, 8), np.uint8)
    heads = np.array([[4, 4]], np.int32)
    heading = np.array([0], np.int8)                         # north: forward is (3, 4)
    board[4, 4] = 1
    board[2, 4] = board[3, 3] = board[3, 5] = 1              # (3, 4) has no free neighbour
    for u in np.linspace(0, 0.999, 9):
        for twin in (S.rollout_move, O.nb_rollout_move):
            assert twin(board, heads, heading, 0, float(u)) in (1, 2)


def test_the_options_are_read_per_seat(monkeypatch):
    from agents.mcts import play as P
    for k in ("MCTS_HOSTILE", "MCTS_HOSTILE_B", "MCTS_ROLLOUT", "MCTS_ROLLOUT_B"):
        monkeypatch.delenv(k, raising=False)
    assert P.knobs() == P.KNOBS_OFF
    monkeypatch.setenv("MCTS_HOSTILE", "0.5")
    monkeypatch.setenv("MCTS_HOSTILE_B", "2:0.25")
    monkeypatch.setenv("MCTS_ROLLOUT_B", "12")
    assert P.hostile() == (1, 0.5) and P.hostile("B") == (2, 0.25)
    assert P.rollout() == 0 and P.rollout("B") == 12
    assert all(type(P.knobs("B")[k]) is type(P.KNOBS_OFF[k]) for k in P.KNOBS_OFF)   # one compiled variant


@pytest.mark.parametrize("settings", [{"MCTS_HOSTILE": "1:0.5"}, {"MCTS_ROLLOUT": "12"},
                                      {"MCTS_LEAF": "life", "MCTS_HOSTILE": "2:0.5", "MCTS_ROLLOUT": "8"}])
def test_play_answers_in_time(monkeypatch, settings):
    """The tournament's call on a 17-rider 128x128 position after a few turns, with the default net and table."""
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_NET", raising=False)
    for k, v in settings.items():
        monkeypatch.setenv(k, v)
    game = TronGame(17, 128, seed=22)
    start = time.perf_counter()                              # the first call: nothing may compile inside play()
    move = P.play(*game.observation(0))
    assert time.perf_counter() - start < MOVE_LIMIT_S
    assert move in ("forward", "left", "right")


def test_on_they_change_the_search():
    """Guards the tests above against agreeing on nothing: switched on, each option changes some tree."""
    changed = {"hostile": 0, "rollout": 0}
    for board, heads, heading, alive, _ in positions(10, seed=14, turns=25):
        me = int(np.flatnonzero(alive)[0])
        base = O.new_tree(256, 2)
        O.nb_search(base, board, heads, heading, alive, me, 40)
        for name, args in (("hostile", (S.LEAF_TERRITORY, 1, 1.0, 0)), ("rollout", (S.LEAF_TERRITORY, 0, 0.0, 10))):
            t = O.new_tree(256, 2)
            O.nb_search(t, board, heads, heading, alive, me, 40, *args)
            changed[name] += not np.array_equal(t[2], base[2])
    assert changed["hostile"] > 0 and changed["rollout"] > 0, changed


def test_the_one_pass_front_equals_the_readable_one():
    """nb_front_territory marks the front during the fill; front_territory looks at every reached cell afterwards.
    Many riders on boards up to 48x48, so ties, heads next to heads and sealed riders all occur."""
    from tron.encoding import DC, DR, TURN, from_game
    from tron.standard.rules import step
    rng = np.random.default_rng(0)
    checked = 0
    for g in range(120):
        n = int(rng.choice([8, 12, 16, 24, 32, 48]))
        R = int(rng.integers(2, min(18, n + 1)))
        board, heads, heading, alive, _ = from_game(TronGame(R, n, seed=1000 + g))
        death = np.full(R, -1, np.int32)
        turn = 0
        for _ in range(int(rng.integers(0, 6 * n))):
            if alive.sum() < 2:
                break
            moves = np.zeros(R, np.int32)
            for i in np.flatnonzero(alive):
                free = [m for m in range(3)
                        if board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                 (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]
                moves[i] = free[int(rng.integers(len(free)))] if free else 0
            turn = step(board, heads, heading, alive, death, turn, moves)
            if rng.random() < 0.1:
                for x, y in zip(S.front_territory(board, heads, alive), O.nb_front_territory(board, heads, alive)):
                    np.testing.assert_array_equal(x, y)
                checked += 1
    assert checked > 200
