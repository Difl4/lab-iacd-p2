"""The search's student (agents/mcts/student.py) gives the trained net's final place on stored positions, built by
the training code itself (student.Games.dense), at the root (drift 0) and at leaves up to 10 turns past it."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
H = os.path.expanduser("~/lab-iacd-data")
MODEL = Path(os.environ.get("STUDENT_MODEL", Path(H) / "student/u4ctx/model.pt"))
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="needs the trained student")


def test_numba_student_is_the_trained_net(tmp_path):
    """STUDENT_MODEL=... picks the model (a --facts one checks the leaf facts too)."""
    import student as ST
    import export as EX
    from agents.mcts import student as S
    games = sorted(Path(H, "rootcnn/games").glob("*.npz"))[:3]
    state = torch.load(MODEL, map_location="cpu")
    facts = "facts_mean" in state
    G = ST.Games(Path(H, "rootcnn/games"), [p.stem for p in games], facts=facts)
    ctx = [np.random.default_rng(k).normal(size=(200, 17, 78)).astype(np.float32) for k in range(len(games))]
    G.ctx = ctx
    net = ST.Net(ctx_mean=state["ctx_mean"].numpy(), ctx_std=state["ctx_std"].numpy(), body="u4",
                 facts_mean=state["facts_mean"].numpy() if facts else None,
                 facts_std=state["facts_std"].numpy() if facts else None)
    net.load_state_dict(state); net.eval()
    EX.export(MODEL, tmp_path / "s.npz")
    w = S.load_student(tmp_path / "s.npz")
    rng = np.random.default_rng(0)
    diffs, n = [], 0
    for k, g in enumerate(G.g):
        T = len(g["heads"]) - 1
        for _ in range(12):
            t = int(rng.integers(12, max(13, T - 1)))
            drift = int(rng.integers(0, 11))
            alive = g["alive"][t]
            i = int(rng.choice(np.flatnonzero(alive)))
            x = G.dense(k, t, i, drift)
            c = G.context(k, t, i, drift)
            with torch.no_grad():
                _, v = net(torch.as_tensor(x[None]), None, None, torch.as_tensor(c[None]))
            ref = float(v[0, EX.FINAL])
            lg = g["laid_grid"].reshape(128, 128)
            board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
            t0 = max(0, t - drift)
            root_board = ((lg >= 0) & (lg <= t0)).astype(np.uint8)
            place = S.frame_place(int(g["heads"][t0, i, 0]), int(g["heads"][t0, i, 1]), int(g["heading"][t0, i]))
            base = S.root_base(root_board, place, c, w)
            got = S.student_place(board, root_board, g["heads"][t].astype(np.int32), g["heading"][t].astype(np.int8),
                                  alive.copy(), i, place, base, w)
            diffs.append(abs(got - ref)); n += 1
    print("max diff", max(diffs), "n", n)
    assert n >= 30 and max(diffs) < 1e-4, (n, max(diffs))
