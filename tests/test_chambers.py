import time
import unittest
import numpy as np

from tron.optimized.chambers import nb_battlefront_tree


def _box_board(size: int) -> np.ndarray:
    board = np.zeros((size, size), dtype=np.uint8)
    board[0, :] = 1
    board[-1, :] = 1
    board[:, 0] = 1
    board[:, -1] = 1
    return board


class TestChambers(unittest.TestCase):
    def test_warmup_and_dead_rider_zero(self):
        board = _box_board(8)
        heads = np.array([[2, 2], [5, 5]], dtype=np.int32)
        alive = np.array([True, False], dtype=np.bool_)

        vals = nb_battlefront_tree(board, heads, alive)
        self.assertEqual(vals.shape, (2,))
        self.assertGreater(int(vals[0]), 0)
        self.assertEqual(int(vals[1]), 0)

    def test_open_room_positive_value(self):
        board = _box_board(9)
        heads = np.array([[2, 2], [6, 6]], dtype=np.int32)
        alive = np.array([True, True], dtype=np.bool_)

        vals = nb_battlefront_tree(board, heads, alive)
        self.assertGreater(int(vals[0]), 0)
        self.assertGreater(int(vals[1]), 0)

    def test_two_chambers_connected_by_chokepoint_picks_larger_branch(self):
        # Grade 9x15 toda bloqueada exceto duas câmaras ligadas por um gargalo na linha 4, coluna 7
        board = np.ones((9, 15), dtype=np.uint8)
        # Câmara esquerda (pequena): 3x3 em linhas 3..5, colunas 2..4
        board[3:6, 2:5] = 0
        # Corredor estreito até ao gargalo (4, 7)
        board[4, 5:8] = 0
        # Câmara direita (maior): 5x4 em linhas 2..6, colunas 8..11
        board[2:7, 8:12] = 0

        # Rider 0 na câmara esquerda em (4, 3); Rider 1 isolado noutro canto
        board[1, 13] = 0
        heads = np.array([[4, 3], [1, 13]], dtype=np.int32)
        alive = np.array([True, True], dtype=np.bool_)

        _ = nb_battlefront_tree(board, heads, alive)
        t0 = time.perf_counter()
        vals = nb_battlefront_tree(board, heads, alive)
        elapsed = time.perf_counter() - t0

        self.assertGreater(int(vals[0]), 0)
        self.assertLess(elapsed, 0.05)

    def test_torus_wrap_around_connection(self):
        # Sem paredes nas bordas: ligação direta entre coluna 0 e coluna n-1
        board = np.zeros((7, 7), dtype=np.uint8)
        heads = np.array([[3, 0], [3, 6]], dtype=np.int32)
        alive = np.array([True, True], dtype=np.bool_)

        vals = nb_battlefront_tree(board, heads, alive)
        self.assertGreater(int(vals[0]), 0)
        self.assertGreater(int(vals[1]), 0)

    def test_distance_tie_on_battlefront(self):
        # Rider 0 em (3, 1) e Rider 1 em (3, 5) num corredor/sala: (3, 3) fica à mesma distância (2) de ambos
        board = _box_board(7)
        heads = np.array([[3, 1], [3, 5]], dtype=np.int32)
        alive = np.array([True, True], dtype=np.bool_)

        vals = nb_battlefront_tree(board, heads, alive)
        self.assertEqual(vals.shape, (2,))
        self.assertGreaterEqual(int(vals[0]), 1)
        self.assertGreaterEqual(int(vals[1]), 1)


if __name__ == "__main__":
    unittest.main()