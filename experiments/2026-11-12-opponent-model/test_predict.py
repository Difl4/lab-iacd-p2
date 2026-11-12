"""predict.py's models on hand-made decisions (pytest test_predict.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402
from predict import Flat, Markov, MarkovFeatures, OnlineShift, OnlineTeam, Uniform, distribution, score  # noqa: E402


def decision(move, prev=0, legal=(1, 1, 1), nfree=None, wall=9, team="t", game=1):
    return dict(move=move, prev=prev, legal=np.array(legal, bool), nfree=sum(legal) if nfree is None else nfree,
                wall=wall, team=team, game=game, net=np.array([1 / 3] * 3))


def test_distribution_puts_p_on_forward_and_splits_the_rest_over_the_legal_turns():
    assert distribution(0.8, np.array([1, 1, 1], bool)).tolist() == pytest.approx([0.8, 0.1, 0.1])
    assert distribution(0.8, np.array([1, 0, 1], bool)).tolist() == pytest.approx([0.8, 0.0, 0.2])
    assert distribution(0.8, np.array([0, 1, 1], bool)).tolist() == pytest.approx([0.0, 0.5, 0.5])   # no forward: p unused


def test_markov_learns_one_rate_per_previous_move_with_a_pseudo_count_prior():
    train = [decision(0, prev=0)] * 9 + [decision(1, prev=0)] + [decision(1, prev=1)] * 3 + [decision(0, prev=1)]
    m = Markov(prior=0.5, strength=0).fit(train)
    assert m.p(decision(0, prev=0)) == pytest.approx(0.9) and m.p(decision(0, prev=1)) == pytest.approx(0.25)
    m = Markov(prior=0.5, strength=2).fit(train)                           # two pseudo-decisions at the prior
    assert m.p(decision(0, prev=0)) == pytest.approx((9 + 1) / 12)


def test_online_team_model_starts_at_the_prior_and_moves_with_the_teams_own_decisions():
    base = Markov(prior=0.5, strength=0).fit([decision(0, prev=0)] * 9 + [decision(1, prev=0)])
    online = OnlineTeam(base, strength=10)
    d = decision(1, prev=0, team="x", game=7)
    assert online.p(d) == pytest.approx(0.9)                               # nothing seen of x yet: the field's rate
    for _ in range(10):
        online.observe(d)                                                  # x turned 10 times after a straight move
    assert online.p(d) == pytest.approx((0.9 * 10 + 0) / 20)
    assert online.p(decision(1, prev=0, team="x", game=8)) == pytest.approx(0.9)   # a new game: forgotten


def test_score_is_the_mean_log_likelihood_and_accuracy_of_the_actual_moves():
    rows = [decision(0), decision(1)]
    ll, acc, n = score(Uniform(), rows)
    assert n == 2 and ll == pytest.approx(np.log(1 / 3)) and acc == pytest.approx(0.5)   # argmax ties go to forward
    flat = Flat(prior=0.5, strength=0).fit([decision(0)] * 3 + [decision(1)])
    ll, acc, _ = score(flat, rows)
    assert ll == pytest.approx((np.log(0.75) + np.log(0.125)) / 2) and acc == 0.5


def test_feature_table_falls_back_to_the_markov_rate_where_it_has_nothing():
    train = [decision(0, prev=0, wall=9)] * 8 + [decision(1, prev=0, wall=9)] * 2 + [decision(1, prev=0, wall=1)] * 4
    m = MarkovFeatures(prior=0.5, strength=0, parent_strength=0).fit(train)
    assert m.p(decision(0, prev=0, wall=1)) == pytest.approx(0.0)         # at a wall: always turned
    assert m.p(decision(0, prev=0, wall=5)) == pytest.approx(8 / 14)      # unseen bucket: the Markov rate (8 straight of 14)


def test_a_rider_is_marked_sealed_from_the_turn_it_is_alone_in_its_region_and_open_game_drops_it(monkeypatch):
    game = dict(size=8, starts=[[1, 1, 0], [5, 5, 0]], moves=[[0, 0]] * 4)
    monkeypatch.setattr(predict.archive, "load", lambda _id: game)
    calls = []

    def isolated(board, heads, alive, me):
        calls.append(me)
        return me == 0 and len(calls) > 4                # rider 0 is cut off from its third turn on

    monkeypatch.setattr(predict, "nb_isolated", isolated)
    rows = predict.game_decisions((dict(id="g"), None))
    assert [(d["turn"], d["sealed"]) for d in rows if d["team"] == "self"][:8] == [
        (0, False), (0, False), (1, False), (1, False), (2, True), (2, False), (3, True), (3, False)]
    assert calls.count(0) == 3                           # once sealed, a rider is not asked about again
    assert all(not d["sealed"] for d in predict.open_game(rows)) and len(predict.open_game(rows)) == 6


def test_the_wall_blind_table_gives_every_wall_distance_the_open_road_rate():
    table = {f"{p},{f},{b}": 0.1 * b + p + f for p in (0, 1) for f in (2, 3) for b in range(1, 6)}
    blind = predict.wall_blind(table)
    assert blind["0,3,1"] == blind["0,3,4"] == table["0,3,5"] and blind["1,2,2"] == table["1,2,5"]
    assert set(blind) == set(table)


def test_the_shift_model_moves_a_team_by_what_it_did_against_what_was_expected_and_keeps_the_tables_shape():
    train = [decision(0, wall=9)] * 9 + [decision(1, wall=9)] + [decision(0, wall=1)] * 2 + [decision(1, wall=1)] * 8
    base = MarkovFeatures(prior=0.5, strength=0, parent_strength=0).fit(train)
    online = OnlineShift(base, strength=20)
    road, wall = decision(0, wall=9, team="x"), decision(0, wall=1, team="x")
    assert online.p(road) == pytest.approx(0.9) and online.p(wall) == pytest.approx(0.2)   # nothing seen: the table
    for _ in range(40):
        online.observe(road)                             # x always keeps straight on open road
    assert 0.9 < online.p(road) < 1.0
    assert 0.2 < online.p(wall) < 0.6                    # more than the field at a wall too, but still a wall
    averaged = OnlineTeam(base, strength=20)
    for _ in range(40):
        averaged.observe(road)
    assert averaged.p(wall) > 0.7                        # the average forgets the wall: what the shift is for


def test_the_report_runs_without_the_net(monkeypatch, capsys):
    rows = [dict(decision(m % 2, prev=m % 2, team="a"), sealed=False) for m in range(8)]
    monkeypatch.setattr(predict, "decisions", lambda *a, **k: list(rows))
    monkeypatch.setattr(sys, "argv", ["predict.py", "--no-net"])
    predict.main()
    assert "net1" not in capsys.readouterr().out
