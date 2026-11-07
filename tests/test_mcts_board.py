"""The whole-board view for the MCTS net: boards rebuilt from a stored game's moves, seen from each rider."""

import numpy as np

from agents.mcts.train.board import coarse_maps, replay, whole_board
from agents.mcts.train.generate import play_game
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.batch import CHANNELS, TRAILS
from tron.optimized.features import nb_rider_window

GAME = dict(seed=5, riders=4, size=32, iterations=30, window=15)


def test_replaying_the_moves_rebuilds_every_sampled_window():
    d = play_game(**GAME)
    k = GAME["window"]
    checked = 0
    for turn, board, heads, heading, alive in replay(GAME["seed"], d["moves"], GAME["size"]):
        for s in np.flatnonzero(d["turn"] == turn):
            out = np.zeros((CHANNELS, k, k), np.uint8)
            nb_rider_window(board, heads, heading, alive, d["rider"][s], out)
            np.testing.assert_array_equal(out, d["window"][s])
            checked += 1
    assert checked == len(d["turn"]) > 0


def test_the_whole_board_view_holds_every_trail_cell_once():
    game = TronGame(4, 32, seed=1)
    for _ in range(10):
        game.step({r.index: "forward" for r in game.alive})
    board, heads, heading, alive, _ = from_game(game)
    for i in range(4):
        view = whole_board(board, heads, heading, alive, i)
        assert view.shape == (CHANNELS, 32, 32)
        assert view[TRAILS].sum() == board.sum()
        assert view[TRAILS, 16, 16] == 1                         # our head, at the centre


def test_coarse_maps_keep_every_trail_cell_and_follow_the_samples():
    d = play_game(**GAME)
    maps = coarse_maps(GAME["seed"], d, GAME["size"], cells=8)
    assert maps.shape == (len(d["turn"]), CHANNELS, 8, 8) and maps.dtype == np.uint8
    for s in (0, len(d["turn"]) // 2, len(d["turn"]) - 1):
        for turn, board, heads, heading, alive in replay(GAME["seed"], d["moves"], GAME["size"]):
            if turn == d["turn"][s]:
                view = whole_board(board, heads, heading, alive, d["rider"][s])
                assert maps[s, TRAILS].sum() == view[TRAILS].sum() == board.sum()
                break
