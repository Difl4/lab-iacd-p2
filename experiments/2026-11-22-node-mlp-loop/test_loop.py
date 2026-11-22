"""The loop's pieces: the teacher searches as the loop's seat does, a label shard is what fovea.py reads, the gate
counts places gained per game."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]


def _game(seed=7, turns=40, riders=6):
    from agents.greedy_space.play import play as greedy
    from tron.engine import TronGame
    game = TronGame(n_riders=riders, size=128, seed=seed)
    rows = []
    for _ in range(turns):
        moves = {r.index: greedy(*game.observation(r.index)) for r in game.alive}
        rows.append("".join({"forward": "F", "left": "L", "right": "R"}[moves[i]] if i in moves else "-"
                            for i in range(riders)))
        game.step(moves)
    return {"seeds": [seed], "moves": [rows]}


def test_the_teacher_starts_from_the_sharp_blend_and_puts_the_mlp_below_the_root():
    import label as L
    from agents.mcts import fovea_root, sharp
    from agents.mcts.optimized import nb_net_input, nb_net_policy, nb_search_net, new_tree
    from agents.mcts.standard import load_net, read_table
    from tron.encoding import from_game
    from tron.engine import TronGame
    board, heads, heading, alive, _ = from_game(TronGame(n_riders=8, size=128, seed=3))
    net, table, mlp = load_net(str(L.NET)), read_table(str(L.TABLE)), fovea_root.load(str(sharp.WEIGHTS))
    prev = np.zeros(8, np.int32)
    tree = new_tree(20000, 5)
    L.teacher(tree, board, heads, heading, alive, 2, 0, prev, 300, net, table, mlp)
    crop, w = net
    x = fovea_root.inputs(board, heads, heading, alive, 2, nb_net_input(board, heads, heading, alive, 2, fovea_root.CROP))
    want = fovea_root.blend(nb_net_policy(w, nb_net_input(board, heads, heading, alive, 2, crop)),
                            fovea_root.policy(mlp, x), sharp.K_OPEN)
    assert np.allclose(tree[5][0], want, atol=1e-6) and tree[1][0] == 300
    plain = new_tree(20000, 5)
    plain[5][0] = want
    nb_search_net(plain, board, heads, heading, alive, 2, 300, w, crop, 1.0, 0, None, table, prev)
    used = (tree[5][1:50, 0] >= 0) & (plain[5][1:50, 0] >= 0)
    assert used.any() and not np.allclose(tree[5][1:50][used], plain[5][1:50][used])   # net1 below: other priors


def test_a_label_shard_is_what_fovea_reads(tmp_path):
    import label as L
    from agents.mcts import sharp
    g = tmp_path / "g" / "games"
    g.mkdir(parents=True)
    (g / "seed_7.json").write_text(json.dumps(_game()))
    out = tmp_path / "shards"
    jobs = L.games_of(g / "seed_7.json")
    os.makedirs(out)
    n = L.one(*jobs[0], str(out), 4, 40, str(sharp.WEIGHTS))
    shard = np.load(next(out.glob("*.npz")))
    assert n == 4 and shard["visits"].shape == (4, 3) and (shard["visits"].sum(1) <= 40).all()
    assert shard["window"].shape == (4, 3, 31, 31) and "start_heads" in shard.files
    feat = tmp_path / "feat"
    env = {**os.environ, "PYTHONPATH": str(REPO), "FOVEA_LAYOUT": "u4", "FOVEA_DRIFT": "10", "WORKERS": "1"}
    fovea = REPO / "experiments" / "2026-11-13-foveated-mlp" / "fovea" / "fovea.py"
    subprocess.run([sys.executable, str(fovea), str(feat), *map(str, out.glob("*.npz"))], check=True, env=env)
    f = np.load(next(feat.glob("*.npz")))
    assert f["coarse"].shape == (4, 1015) and f["heads"].shape == (4, 64)


def test_the_gate_counts_the_currents_place_minus_the_candidates(tmp_path):
    import loop
    lineup = ["experiments.2026-11-22-node-mlp-loop.agent:play", "experiments.2026-11-22-node-mlp-loop.agent:play_b"] * 2
    p = tmp_path / "seed_1.json"
    p.write_text(json.dumps({"lineup": lineup, "results": [[{"rank": 1}, {"rank": 3}, {"rank": 2}, {"rank": 4}]]}))
    assert loop.gained([p]) == [2.0]                     # current 3.5, candidate 1.5


def test_a_remote_host_gets_its_own_paths_for_the_files_a_seat_reads(tmp_path):
    import loop
    root = tmp_path / "nodeloop"
    host = {"ssh": "desktop", "code": "/far/code", "data": "/far/data"}
    assert loop.remote_path(str(root / "gen_002" / "mlp.npz"), root, host) == "/far/data/gen_002/mlp.npz"
    assert loop.remote_path(str(loop.REPO / "agents/mcts/weights/fovea_u4_drift.npz"), root, host) == \
        "/far/code/agents/mcts/weights/fovea_u4_drift.npz"
    assert loop.remote_path("", root, host) == ""
    assert loop.remote_path(str(root / "x.npz"), root, {"ssh": None, "code": "/far/code"}) == str(root / "x.npz")


def test_the_value_heads_search_target_is_the_roots_visit_weighted_value():
    """fovea_train.search_value (the trainer imports the scoring tools beside it, so the function is read from its
    source here)."""
    import ast
    src = (REPO / "experiments/2026-11-13-foveated-mlp/fovea/fovea_train.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "search_value")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), "fovea_train.py", "exec"), ns)
    visits = np.array([[30, 10, 0], [0, 0, 0]])
    q = np.array([[0.6, 0.2, 0.9], [0.5, 0.5, 0.5]])
    v = ns["search_value"](visits, q)
    assert np.isclose(v[0], (30 * 0.6 + 10 * 0.2) / 40) and np.isnan(v[1])


def test_the_value_gate_counts_the_move_pairs_a_leaf_orders_as_the_search():
    import value_gate as G
    kids = [(0.60, 0.9, 0.1), (0.50, 0.5, 0.3), (0.59, 0.2, 0.2)]   # (search value, learned, territory)
    # pairs apart by > 0.02: (0.60, 0.50) and (0.50, 0.59); (0.60, 0.59) too close to count
    assert G.agreement(kids, 1) == 0.5                  # learned: right on the first, wrong on the second
    assert G.agreement(kids, 2) == 0.0                  # territory: wrong on both
    assert G.agreement(kids[:1], 1) is None


def test_each_explored_move_gives_the_position_after_it_with_that_moves_value(tmp_path, monkeypatch):
    import label as L
    monkeypatch.setenv("FOVEA_LAYOUT", "u4")
    import children as C
    from agents.mcts import sharp
    g = tmp_path / "g" / "games"
    g.mkdir(parents=True)
    (g / "seed_7.json").write_text(json.dumps(_game()))
    shards = tmp_path / "shards"
    os.makedirs(shards)
    L.one(*L.games_of(g / "seed_7.json")[0], str(shards), 6, 120, str(sharp.WEIGHTS))
    src = next(shards.glob("*.npz"))
    d = np.load(src)
    monkeypatch.setattr(C, "MIN_VISITS", 10)
    n = C.one(str(src), str(tmp_path / "cs"), str(tmp_path / "cf"), 100)
    out = np.load(tmp_path / "cs" / ("child_" + src.name))
    f = np.load(tmp_path / "cf" / ("child_" + src.name))
    explored = sorted(float(q) for k in range(len(d["turn"])) if (d["visits"][k] >= 10).sum() >= 2
                      for q, v in zip(d["q"][k], d["visits"][k]) if v >= 10)
    assert n > 0 and n <= len(explored) and (out["kind"] == 0).all() and out["visits"].sum() == 0
    assert all(np.isclose(explored, v, atol=1e-6).any() for v in out["value"])  # each target one explored move's value
    assert (out["turn"] >= 1).all() and f["coarse"].shape == (n, 1015) and f["heads"].shape == (n, 64)
