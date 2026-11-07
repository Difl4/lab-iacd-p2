"""agents/mm_paranoid: with one opponent it is agents/mm_delay_loss; with two it sees the second one coming."""

import unittest
from unittest import mock

import numpy as np

from agents.mm_delay_loss import search as delay_loss
from agents.mm_paranoid import search as paranoid
from tests.test_agent_contract import boards
from tron.encoding import FORWARD, NORTH, RIGHT, SOUTH, WEST, from_game


def head_on_position():
    """We head north at (8, 4). The nearest opponent A, at (8, 3), heads west, away from us. The second,
    B at (6, 4), heads south: straight ahead of us is a cell it can enter on the same turn. Walls make
    the right turn lead to less room, so seeing only A we would go straight ahead."""
    board = np.zeros((16, 16), np.uint8)
    board[9:16, 6] = 1
    board[8, 7:16] = 1
    heads = np.array([[8, 4], [8, 3], [6, 4]], np.int32)
    for r, c in heads:
        board[r, c] = 1
    heading = np.array([NORTH, WEST, SOUTH], np.int8)
    return board, heads, heading, np.ones(3, np.bool_)


class Paranoid(unittest.TestCase):

    def test_one_opponent_plays_like_delay_loss(self):
        with mock.patch.object(paranoid, "OPPONENTS", 1), \
                mock.patch.object(paranoid, "MAX_DEPTH", 2), mock.patch.object(delay_loss, "MAX_DEPTH", 2), \
                mock.patch.object(paranoid, "TIME_LIMIT", 60), mock.patch.object(delay_loss, "TIME_LIMIT", 60):
            for game in boards(40, seed=11):
                board, heads, heading, alive, _ = from_game(game)
                me = int(np.flatnonzero(alive)[0])
                with self.subTest():   # neither policy writes to its arguments
                    self.assertEqual(paranoid.policy(board, heads, heading, alive, me, 0.0),
                                     delay_loss.policy(board, heads, heading, alive, me, 0.0))

    def test_the_second_opponent_is_seen(self):
        with mock.patch.object(paranoid, "OPPONENTS", 1):
            self.assertEqual(paranoid.policy(*head_on_position(), 0, 0.0), FORWARD)
        with mock.patch.object(paranoid, "OPPONENTS", 2):
            self.assertEqual(paranoid.policy(*head_on_position(), 0, 0.0), RIGHT)


if __name__ == "__main__":
    unittest.main()
