"""walls.py v2 (OPEN split per rider): the targets and the warm start from v1."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(DEPS / "2026-11-10-root-cnn")]

import walls as W  # noqa: E402
from walls_labels import DEAD, OPEN, START  # noqa: E402


def test_open_cells_target_the_rider_that_lays_them():
    R, n = 3, 4
    laid = np.full((n, n), -1, np.int64); laid[0, 0] = 0; laid[0, 1] = 5; laid[0, 2] = 9; laid[0, 3] = 2
    who = np.zeros((n, n), np.int8); who[0, 1] = 2; who[0, 2] = 1
    cls = np.full((n, n), DEAD, np.int8); cls[0, 0] = START; cls[0, 1] = OPEN; cls[0, 2] = 1; cls[0, 3] = OPEN
    s = {"game": (laid, None, None), "t": 3, "cls": cls, "who": who}
    v1 = W.wall_targets([s], R)[0]
    v2 = W.wall_targets([s], R, per_rider_open=True)[0]
    assert v1[0, 1] == R and v2[0, 1] == R + 2           # OPEN, laid by rider 2 after t
    assert v1[0, 2] == 1 and v2[0, 2] == 1               # rider 1's region
    assert v2[0, 0] == W.IGNORE and v2[0, 3] == W.IGNORE  # the start, and a cell filled by t
    assert v1[1, 1] == R + 1 and v2[1, 1] == 2 * R       # DEAD


def test_v2_warm_started_from_v1_starts_at_v1():
    torch.manual_seed(0)
    B, R, Wd, n = 2, 4, 8, 5
    v1, v2 = W.WallHead(Wd), W.WallHead(Wd, per_rider_open=True)
    for p in v1.parameters():
        torch.nn.init.normal_(p)
    net1, net2 = torch.nn.Module(), torch.nn.Module()
    net1.walls, net2.walls = v1, v2
    net2.walls.per_rider_open = True
    W.warm_start(net2, {f"walls.{k}": v for k, v in v1.state_dict().items()})
    h = torch.randn(B, R, Wd, n, n)
    alive = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.bool)
    p1 = torch.log_softmax(v1(h, alive), 1)
    p2 = torch.log_softmax(v2(h, alive), 1)
    assert p2.shape[1] == 2 * R + 1
    assert torch.allclose(p2[:, :R].exp() * alive[:, :, None, None], p1[:, :R].exp() * alive[:, :, None, None],
                          atol=1e-6)
    assert torch.allclose(p2[:, R:2 * R].logsumexp(1), p1[:, R], atol=1e-5)   # OPEN by anyone = v1's OPEN
    assert torch.allclose(p2[:, 2 * R], p1[:, R + 1], atol=1e-5)              # DEAD
    o = p2[:, R:2 * R].exp()
    assert torch.allclose(o[0, 0], o[0, 1], atol=1e-6) and float(o[0, 2].max()) < 1e-6   # shared equally, dead out
