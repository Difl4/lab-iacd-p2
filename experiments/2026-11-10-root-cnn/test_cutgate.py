"""cutgate.py's cases and scores on a hand-made game (pytest test_cutgate.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutgate import above, events, looked, mean_ci, ranking, ranking_ci, score, steps, contested  # noqa: E402
from test_labels import big_room  # noqa: E402


def game(right_columns):
    """Walls everywhere but a left room (5 x 5), a corridor three cells long and a right room of 5 rows; rider 0
    rides from the left room through the corridor into the right one in five turns, rider 1 sits in a wall."""
    n = 16
    laid = np.zeros((n, n), np.int16)
    laid[4:9, 1:6] = -1
    laid[4:9, 9:9 + right_columns] = -1
    path = [(6, 4), (6, 5), (6, 6), (6, 7), (6, 8), (6, 9)]
    for t, rc in enumerate(path):
        laid[rc] = t
    heads = np.zeros((6, 2, 2), np.int16)
    heads[:, 0] = path
    return dict(laid=laid, heads=heads, alive=np.ones((6, 2), np.bool_), vor=np.zeros((1, n, n), np.int8))


def test_a_rider_riding_into_the_smaller_room_is_a_case():
    cases = list(events(game(2), every=10, ks=(3, 5)))
    assert [(e["t"], e["k"], e["rider"], e["new"]) for e in cases] == [(0, 3, 0, True), (0, 5, 0, False)]
    ev = cases[1]
    assert ev["lost"].sum() == 5 * 5 - 2 and ev["lost"][4:9, 1:6].sum() == 23      # the left room, less its two cells
    assert ev["kept"].sum() == 5 * 2 - 1 and ev["kept"][4:9, 9:11].sum() == 9      # the right room, less its head
    # three turns ahead it is in the corridor: the left room is lost already, the right room all kept
    assert cases[0]["lost"].sum() == 23 and cases[0]["kept"].sum() == 10 + 1


def test_riding_into_the_larger_room_is_not_a_case():
    assert list(events(game(6), every=10, ks=(3, 5))) == []
    # it is still looked at, as is the rider that never moves: the warning's rows that are not cases
    assert [(t, k, i, ev) for t, k, i, ev in looked(game(6), every=10, ks=(3, 5))] == [
        (0, 3, 0, None), (0, 5, 0, None), (0, 3, 1, None), (0, 5, 1, None)]
    assert [(k, i, ev is not None) for _, k, i, ev in looked(game(2), every=10, ks=(3, 5))] == [
        (3, 0, True), (5, 0, True), (3, 1, False), (5, 1, False)]


def test_a_choke_another_rider_gets_to_first_or_tied():
    board, head = big_room()
    assert contested(board, head, np.array([[5, 6]]))       # 3 moves from A's cell above the corridor; the rider 4
    assert not contested(board, head, np.array([[14, 10]])) # in the wall beside the large room's far corner
    assert not contested(board, head, np.zeros((0, 2), np.int64))
    board[5, 6] = 0
    assert contested(board, head, np.array([[5, 7]]))       # one cell further: 4 moves to (5, 3), like the rider
    board[5, 7] = 0
    assert not contested(board, head, np.array([[5, 8]]))   # 5 moves: the rider is first at every choke cell


def test_ranking_and_its_interval():
    y = np.array([True, False, False, True])
    assert ranking(np.array([3.0, 1.0, 2.0, 4.0]), y) == 1.0
    assert ranking(np.array([1.0, 1.0, 1.0, 1.0]), y) == 0.5
    assert np.isnan(ranking(np.array([1.0, 2.0]), np.array([True, True])))
    rng = np.random.default_rng(0)
    rows = [dict(game=s, case=bool(c), good=float(c) + rng.random() * 0.1, coin=rng.random(), gap=float("nan") if s == 0 else 1.0)
            for s in range(30) for c in (0, 1, 0)]
    each, to_first, n, cases = ranking_ci(rows, ["coin", "good"], np.random.default_rng(1), draws=100)
    assert (n, cases) == (90, 30)
    assert each[1][0] == 1.0 and each[1][1] == (1.0, 1.0)
    assert each[0][1][0] < 0.5 < each[0][1][1]              # a coin's interval holds 0.5
    assert to_first[0][0] == 0.0 and to_first[1][1][0] > 0  # the good score is above the coin, paired
    assert ranking_ci(rows, ["coin", "gap"], np.random.default_rng(1), draws=10)[2] == 87     # rows with nan left out
    assert ranking_ci([], ["coin"], np.random.default_rng(1))[2:] == (0, 0)


def test_a_rider_dead_before_the_horizon_is_looked_at_on_its_last_living_turn():
    g = game(2)
    g["alive"][5, 0] = False                                # dies entering the right room
    cases = list(events(g, every=10, ks=(3, 5)))
    assert [(e["k"], e["rider"], e["new"]) for e in cases] == [(3, 0, True), (5, 0, False)]
    assert cases[1]["lost"].sum() == 23 and cases[1]["kept"].sum() == 10      # turn 4, at the corridor's end
    g["alive"][1:, 0] = False                               # dies at once: nothing had happened yet
    assert [(k, i, ev) for _, k, i, ev in looked(g, every=10, ks=(3, 5)) if i == 0] == [(3, 0, None), (5, 0, None)]


def test_a_small_loss_is_not_a_case():
    assert len(list(events(game(2), every=10, ks=(3, 5), least=23))) == 2   # 23 cells lost
    assert list(events(game(2), every=10, ks=(3, 5), least=24)) == []


def test_scores_of_a_perfect_a_blind_and_a_wrong_forecast():
    ev = list(events(game(2), every=10, ks=(5,)))[0]
    perfect = ev["kept"].astype(np.float64)
    assert score(perfect, ev) == dict(order=1.0, seen=1.0, alarm=0.0)
    blind = np.ones((16, 16))                               # territory: every cell stays the rider's
    assert score(blind, ev) == dict(order=0.5, seen=0.0, alarm=0.0)
    assert score(1 - perfect, ev) == dict(order=0.0, seen=0.0, alarm=1.0)
    none_kept = dict(ev, kept=np.zeros((16, 16), np.bool_))
    s = score(perfect, none_kept)
    assert np.isnan(s["order"]) and np.isnan(s["alarm"]) and s["seen"] == 1.0


def test_above_counts_ties_as_half():
    assert above(np.array([2.0, 2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)
    assert above(np.array([3.0]), np.array([1.0, 2.0])) == 1.0
    assert np.isnan(above(np.array([]), np.array([1.0])))


def test_steps_from_the_head():
    g = game(2)
    d = steps((g["laid"] == 0).astype(np.uint8), np.array([6, 4]))
    assert d[6, 5] == 1 and d[6, 9] == 5 and d[4, 2] == 4 and d[0, 0] == -1 and d[6, 4] == -1


def test_mean_ci_resamples_games_and_skips_nan():
    games = np.array([1, 1, 2, 2, 3])
    m, (lo, hi), n = mean_ci(games, np.array([0.0, 1.0, 1.0, np.nan, 0.5]), np.random.default_rng(0))
    assert n == 4 and m == pytest.approx(0.625) and lo <= m <= hi and lo < hi
