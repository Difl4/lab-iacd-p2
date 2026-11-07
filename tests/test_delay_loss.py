"""agents/mm_delay_loss: in a lost position it holds on as long as it can."""

import unittest

import numpy as np

from agents.mm_delay_loss import search as delay_loss
from tron.encoding import NORTH, EAST, RIGHT


def lost_position():
    """We head north at (4, 4): forward and left crash at once, right enters a 2-cell dead end.
    The opponent sits in the middle of a free 3x3 room of its own, so it outlives us either way."""
    board = np.ones((8, 8), np.uint8)
    board[4, 5] = board[4, 6] = 0           # our dead end
    board[0:3, 0:3] = 0                     # its room
    board[1, 1] = 1                         # its head
    heads = np.array([[4, 4], [1, 1]], np.int32)
    heading = np.array([NORTH, EAST], np.int8)
    return board, heads, heading, np.ones(2, np.bool_)


class DelayLoss(unittest.TestCase):

    def test_a_sure_loss_takes_the_move_that_survives_longest(self):
        self.assertEqual(delay_loss.policy(*lost_position(), 0, 0.0), RIGHT)


if __name__ == "__main__":
    unittest.main()
