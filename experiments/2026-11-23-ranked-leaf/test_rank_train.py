"""The ranked leaf's trainer: sibling pairs stay inside one position, the loss points the right way, and what it saves
is what value_gate.py scores."""
import os
import sys
from pathlib import Path

os.environ["FOVEA_LAYOUT"], os.environ["FOVEA_K"] = "u4", "8"   # the loop's layout, before fovea is imported

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-11-22-node-mlp-loop")]
import rank_train as R  # noqa: E402


def test_pairs_are_siblings_apart_by_more_than_the_gap_with_the_higher_first():
    value = np.array([0.9, 0.5, 0.52, 0.1, 0.8, 0.3], np.float32)
    group = np.array([0, 0, 0, 1, 1, -1])
    a, b, s = R.sibling_pairs(value, group, gap=0.08)
    got = {(int(x), int(y), float(z)) for x, y, z in zip(a, b, s)}
    assert got == {(0, 1, 1.0), (0, 2, 1.0), (3, 4, -1.0)}       # 1-2 within the gap, 5 a root row, 0-3 two positions


def test_the_rank_loss_punishes_the_wrong_order_and_is_log2_when_blind():
    a, b, s = torch.tensor([0]), torch.tensor([1]), torch.tensor([1.0])
    right, wrong = R.rank_loss(torch.tensor([2.0, 0.0]), a, b, s), R.rank_loss(torch.tensor([0.0, 2.0]), a, b, s)
    assert right < 0.2 < wrong
    assert abs(float(R.rank_loss(torch.tensor([1.0, 1.0]), a, b, s)) - np.log(2)) < 1e-6


def _shards(tmp, n_games=2, n=12):
    import fovea as F
    rng = np.random.default_rng(0)
    (tmp / "s").mkdir(); (tmp / "c").mkdir(); (tmp / "f").mkdir()
    roots = []
    for g in range(n_games):
        for name, kind in ((f"seed_{g}.npz", "root"), (f"child_seed_{g}.npz", "child")):
            d = dict(window=rng.integers(0, 2, (n, 3, 31, 31)).astype(np.uint8), alive_count=np.full(n, 9, np.int32),
                     value=rng.random(n).astype(np.float32), turn=np.repeat(np.arange(n // 3), 3).astype(np.int32),
                     rider=np.zeros(n, np.int32), kind=np.zeros(n, np.int8), iterations=np.zeros(n, np.int32),
                     visits=np.zeros((n, 3), np.int32), q=np.zeros((n, 3), np.float32),
                     territory=rng.random(n).astype(np.float32))
            if kind == "root":
                d["visits"] = rng.integers(0, 50, (n, 3)).astype(np.int32)
                d["q"] = rng.random((n, 3)).astype(np.float32)
            np.savez(tmp / ("s" if kind == "root" else "c") / name, **d)
            np.savez(tmp / "f" / name, coarse=rng.random((n, F.COARSE)).astype(np.float16),
                     heads=rng.random((n, F.HEADS)).astype(np.float16))
        roots.append(str(tmp / "s" / f"seed_{g}.npz"))
    return roots


def test_two_games_children_at_the_same_turn_are_different_positions(tmp_path):
    roots = _shards(tmp_path)
    tr, va = R.split(roots, tmp_path / "c", 0)
    _, _, _, group, _ = R.rows([p for p in tr if "child_" in p], tmp_path / "f")
    assert len(set(group[:12])) == 4 and not set(group[:12]) & set(group[12:])


def test_what_it_saves_is_what_the_value_gate_loads_and_scores_the_same(tmp_path):
    from value_gate import Value
    roots = _shards(tmp_path)
    tr, va = R.split(roots, tmp_path / "c", 1)
    assert [Path(p).name for p in va] == ["seed_1.npz", "child_seed_1.npz"]
    xb, xh, _, _, terr = R.rows(va, tmp_path / "f")
    x = R.floats(torch.as_tensor(xb), torch.as_tensor(xh), torch.arange(len(xb)))
    for hybrid in (False, True):
        net, report = R.train(tr, va, tmp_path / "f", rank_weight=1.0, passes=1, seed=0, log=lambda m: None,
                              hybrid=hybrid)
        R.save(net, report, tmp_path / "m.json")
        v = Value(tmp_path / "m.pt")                              # strict loading: same layers, same shapes
        assert bool(v.hybrid) == hybrid
        with torch.no_grad():
            assert torch.allclose(v.logit(x, terr).float(), net.cpu()(x, torch.as_tensor(terr)), atol=1e-4)


def test_an_untrained_hybrid_leaf_is_territory():
    net = R.Net(10, hybrid=True)
    t = torch.tensor([0.1, 0.5, 0.93])
    with torch.no_grad():
        assert torch.allclose(torch.sigmoid(net(torch.randn(3, 10), t)), t, atol=1e-6)


def test_a_head_on_the_move_mlps_frozen_trunk_leaves_the_trunk_as_the_search_computes_it(tmp_path):
    from agents.mcts import fovea_root
    from value_gate import Value
    roots = _shards(tmp_path)
    tr, va = R.split(roots, tmp_path / "c", 1)
    xb, xh, _, _, terr = R.rows(va, tmp_path / "f")
    x = R.floats(torch.as_tensor(xb), torch.as_tensor(xh), torch.arange(len(xb)))
    rng = np.random.default_rng(1)
    width = x.shape[1]
    mlp = {"w0": rng.standard_normal((width, 256)).astype(np.float32) * 0.05, "b0": rng.standard_normal(256).astype(np.float32),
           "w1": rng.standard_normal((256, 128)).astype(np.float32) * 0.05, "b1": rng.standard_normal(128).astype(np.float32),
           "wp": rng.standard_normal((128, 3)).astype(np.float32), "bp": np.zeros(3, np.float32)}
    np.savez(tmp_path / "mlp.npz", **mlp)
    net, report = R.train(tr, va, tmp_path / "f", rank_weight=1.0, passes=2, seed=0, log=lambda m: None, hybrid=True,
                          trunk=np.load(tmp_path / "mlp.npz"))
    R.save(net, report, tmp_path / "m.json")
    v = Value(tmp_path / "m.pt")
    h = np.maximum(np.maximum(x.numpy() @ mlp["w0"] + mlp["b0"], 0) @ mlp["w1"] + mlp["b1"], 0)
    with torch.no_grad():
        assert np.allclose(v.net(x).numpy(), h, atol=1e-4)          # the trunk untouched by training
    p = fovea_root.policy(tuple(mlp[k] for k in ("w0", "b0", "w1", "b1", "wp", "bp")), x.numpy()[0])
    z = h[0] @ mlp["wp"] + mlp["bp"]
    assert np.allclose(p, np.exp(z - z.max()) / np.exp(z - z.max()).sum(), atol=1e-5)   # and it is the move MLP's
