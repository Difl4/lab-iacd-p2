"""predict.py's models on hand-made decisions (pytest test_predict.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import Flat, Markov, MarkovFeatures, OnlineTeam, Uniform, distribution, score  # noqa: E402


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
