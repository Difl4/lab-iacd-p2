"""agents/mcts life_value: the lifetime leaf (MCTS_LEAF=life). Twins agree, the front finds who is sealed off,
and a search with it is the same tree in both twins."""

import time

import numpy as np
import pytest

from agents.mcts import optimized as O
from agents.mcts import standard as S
from tron.encoding import DC, DR, TURN, from_game
from tron.engine import MOVE_LIMIT_S, TronGame
from tron.standard.features import territory
from tron.standard.fill import isolated, region
from tron.standard.rules import step


def positions(count, seed, turns=80):
    """Positions from small boards where every rider plays a random move that does not hit a trail, long enough
    that some riders end up sealed off: (board, heads, heading, alive)."""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(count):
        board, heads, heading, alive, _ = from_game(TronGame(int(rng.integers(2, 7)), int(rng.choice([8, 12, 16])),
                                                             seed=seed + g))
        n = board.shape[0]
        death = np.full(len(alive), -1, np.int32)
        turn = 0
        for _ in range(int(rng.integers(0, turns))):
            if alive.sum() < 2:
                break
            moves = np.zeros(len(alive), np.int32)
            for i in np.flatnonzero(alive):
                free = [m for m in range(3)
                        if board[(heads[i, 0] + DR[(heading[i] + TURN[m]) % 4]) % n,
                                 (heads[i, 1] + DC[(heading[i] + TURN[m]) % 4]) % n] == 0]
                moves[i] = free[int(rng.integers(len(free)))] if free else 0
            turn = step(board, heads, heading, alive, death, turn, moves)
        if alive.sum() >= 2:
            out.append((board, heads, heading, alive, None))
    return out


def test_owned_is_the_territory_and_the_twins_agree():
    for board, heads, heading, alive, _ in positions(60, seed=1):
        owned, front, even = S.front_territory(board, heads, alive)
        np.testing.assert_array_equal(owned, territory(board, heads, alive))
        for x, y in zip((owned, front, even), O.nb_front_territory(board, heads, alive)):
            np.testing.assert_array_equal(x, y)


def test_no_front_means_sealed_off():
    """front == 0 exactly when fill.isolated says nobody else can reach the rider's region."""
    seen_sealed = 0
    for board, heads, heading, alive, _ in positions(150, seed=2):
        if alive.sum() < 2:
            continue
        _, front, _ = S.front_territory(board, heads, alive)
        for i in np.flatnonzero(alive):
            if not region(board, heads[i, 0], heads[i, 1]).any():
                continue                        # no free cell left: both say nothing useful
            sealed = isolated(board, heads, alive, i)
            seen_sealed += sealed
            assert (front[i] == 0) == sealed, (i, front[i])
    assert seen_sealed > 10                      # the positions do contain sealed-off riders


def test_a_contested_cell_counts_half_a_sealed_one():
    """1000 cells sealed off (balanced colours) are 1000 turns; 1000 cells still in contact, 600."""
    assert S.life(1000, 0, 500) == 1000.0
    assert S.life(1000, 3, 500) == S.LIFE_OWNED * 1000 + S.LIFE_BASE == 600.0
    assert S.life(1000, 0, 800) == 2 * 200 + 1          # a colour surplus cannot be filled


def test_life_value_twins_agree():
    for board, heads, heading, alive, _ in positions(60, seed=3):
        n0 = int(alive.sum())
        if n0 < 2:
            continue
        for me in np.flatnonzero(alive):
            assert S.life_value(board, heads, alive, alive, me, n0) == pytest.approx(
                O.nb_life_value(board, heads, alive, alive, me, n0), abs=1e-12)


def test_a_search_with_the_life_leaf_is_the_same_tree_in_both_twins():
    for board, heads, heading, alive, _ in positions(12, seed=4, turns=20):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_forest(2, 256, seed=5), O.new_forest(2, 256, seed=5)
        S.forest_search(a, board, heads, heading, alive, me, 40, S.LEAF_LIFE)
        O.nb_forest_search(b, board, heads, heading, alive, me, 40, S.LEAF_LIFE)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_the_default_leaf_is_unchanged():
    """Leaving leaf out is LEAF_TERRITORY: the same tree as before this option existed."""
    for board, heads, heading, alive, _ in positions(8, seed=6, turns=20):
        me = int(np.flatnonzero(alive)[0])
        a, b = S.new_tree(256, 9), S.new_tree(256, 9)
        S.search(a, board, heads, heading, alive, me, 40)
        S.search(b, board, heads, heading, alive, me, 40, S.LEAF_TERRITORY)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_the_leaf_is_chosen_per_seat(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_LEAF", raising=False)
    monkeypatch.delenv("MCTS_LEAF_B", raising=False)
    assert P.leaf() == P.leaf("B") == S.LEAF_TERRITORY            # unset: the territory leaf, as before
    monkeypatch.setenv("MCTS_LEAF", "life")
    assert P.leaf() == P.leaf("B") == S.LEAF_LIFE                 # a seat without its own value takes the shared one
    monkeypatch.setenv("MCTS_LEAF_B", "territory")
    assert (P.leaf(), P.leaf("B")) == (S.LEAF_LIFE, S.LEAF_TERRITORY)


def test_puct_is_chosen_per_seat(monkeypatch):
    from agents.mcts import play as P
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.setenv("MCTS_PUCT", "1.0")
    monkeypatch.setenv("MCTS_PUCT_B", "2.5")
    assert P.net()[2] == 1.0
    assert P.net("MCTS_NET", "B")[2] == 2.5


def test_play_with_the_life_leaf_answers_in_time(monkeypatch):
    """The tournament's call on a 17-rider 128x128 opening, with the default net and the life leaf."""
    from agents.mcts import play as P
    from tron.encoding import move_name
    monkeypatch.delenv("MCTS_NET", raising=False)
    monkeypatch.setenv("MCTS_LEAF", "life")
    game = TronGame(17, 128, seed=21)
    start = time.perf_counter()
    move = P.play(*game.observation(0))
    assert time.perf_counter() - start < MOVE_LIMIT_S
    assert move in {move_name(m) for m in range(3)}
