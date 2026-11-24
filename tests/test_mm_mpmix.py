"""agents/mm_mpmix: MP-Mix's choice of search (Algorithm 1) between mm_brs_fast, mm_offensive and mm_maxn."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_mpmix import search as mpmix
from tron.encoding import EAST, NORTH, WEST


def position():
    board = np.zeros((32, 32), np.uint8)
    heads = np.array([[10, 10], [10, 14], [20, 20], [2, 2]], np.int32)
    for r, c in heads:
        board[r, c] = 1
    return board, heads, np.array([EAST, WEST, NORTH, EAST], np.int8), np.ones(4, np.bool_)


def counts(*values):
    return mock.patch.object(mpmix, "nb_territory", return_value=np.array(values, np.int32))


class MpMix(unittest.TestCase):

    def choose(self, *values, team=(1, 2)):
        board, heads, _, alive = position()
        with counts(*values):
            return mpmix.choose(board, heads, alive, 0, list(team))

    def test_we_lead_by_td_paranoid(self):
        self.assertEqual(self.choose(900, 600, 500, 5000), "paranoid")     # rider 3 is not in the team

    def test_a_member_leads_by_to_offensive(self):
        self.assertEqual(self.choose(500, 900, 600, 0), "offensive")

    def test_small_edge_maxn(self):
        self.assertEqual(self.choose(900, 800, 100, 0), "maxn")             # we lead, by less than TD
        self.assertEqual(self.choose(100, 800, 700, 0), "maxn")             # a member leads, by less than TO

    def test_infinite_thresholds_are_plain_maxn(self):
        with mock.patch.object(mpmix, "TD", np.inf), mock.patch.object(mpmix, "TO", np.inf):
            self.assertEqual(self.choose(5000, 10, 10, 0), "maxn")
            self.assertEqual(self.choose(10, 5000, 10, 0), "maxn")

    def test_policy_runs_the_chosen_search(self):
        board, heads, heading, alive = position()
        with mock.patch.object(mpmix.brs, "policy", return_value=1) as brs, \
                mock.patch.object(mpmix.offensive, "policy", return_value=2) as off, \
                mock.patch.object(mpmix.maxn, "policy", return_value=0) as maxn:
            for mode, move in (("paranoid", 1), ("offensive", 2), ("maxn", 0)):
                with mock.patch.object(mpmix, "choose", return_value=mode):
                    self.assertEqual(mpmix.policy(board, heads, heading, alive, 0, 0.0), move)
            self.assertEqual((brs.call_count, off.call_count, maxn.call_count), (1, 1, 1))

    def test_policy_plays_a_legal_move(self):
        board, heads, heading, alive = position()
        mpmix.maxn.stop = 0.0
        self.assertIn(mpmix.policy(board, heads, heading, alive, 0, 0.0), (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
