"""The loop's pieces: the teacher searches as the loop's seat does, a label shard is what fovea.py reads, the gate
counts places gained per game."""
import json
import os
import time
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


def test_within_a_stretch_of_a_game_a_leaf_is_judged_without_the_games_phase():
    import value_gate as G
    search = np.array([0.2, 0.4, 0.6, 0.3, 0.5, 0.7])
    groups = [(0, 0)] * 3 + [(0, 1)] * 3
    phase_off = search + np.array([0.5] * 3 + [-0.5] * 3)          # orders every stretch right, its phases wrong
    assert G.within(phase_off, search, groups) > 0.999 > np.corrcoef(phase_off, search)[0, 1] + 0.5


def test_the_gate_passes_ordering_ahead_with_the_calibration_kept_not_territorys_own_root_value():
    import value_gate as G
    assert G.passes(0.83, 0.2)                          # the 23 Nov hybrid: 0.83 against territory's 0.92
    assert not G.passes(0.48, 0.2)                      # ordering bought with the calibration
    assert not G.passes(0.95, -0.01)                    # calibrated, ordering not shown ahead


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
    # each row's territory is the leaf value_gate.py scores at that child (the gate reads full searches only: the
    # shard is marked as one, its positions are the same)
    import value_gate as VG
    full = tmp_path / "full" / src.name
    full.parent.mkdir()
    np.savez(full, **{**{k: d[k] for k in d.files}, "iterations": np.full(len(d["turn"]), 800, np.int32)})
    monkeypatch.setattr(VG, "MIN_VISITS", 10)
    gate = {(round(q, 5), round(t, 5)) for r in VG.positions(str(full), lambda *a: 0.0, 10 ** 6) for q, _, t in r[3]}
    assert gate and all((round(float(v), 5), round(float(t), 5)) in gate
                        for v, t in zip(out["value"], out["territory"]))


def test_a_job_seats_its_game_as_paired_arms_does():
    import jobs
    script = (REPO / "experiments/2026-11-20-root-prior/paired_arms.sh").read_text()
    line = next(x for x in script.splitlines() if "seats=()" in x).strip()
    for seed in (0, 5, 15, 16, 9915003):
        bash = f'ARMS="a:x b:y c:z"; s={seed}; {line}; k=$((s % 16)); seats=("${{seats[@]:k}}" "${{seats[@]:0:k}}"); ' \
               'echo "${seats[@]}"'
        got = subprocess.run(["bash", "-c", bash], capture_output=True, text=True, check=True).stdout.split()
        assert jobs.seats(["a:x", "b:y", "c:z"], seed) == got


def _server(root, lease=3600):
    import threading
    import jobs
    server = jobs.serve(root, host="127.0.0.1", port=0, code="c0de", lease=lease)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", jobs.token(root)


def test_the_server_hands_out_each_game_checks_what_comes_back_and_writes_it(tmp_path):
    import jobs
    mlp = tmp_path / "mlp.npz"
    mlp.write_bytes(b"weights")
    assert jobs.enqueue(tmp_path, "gen_001/gate", 100, 2, "m:play m:play_b", {"LOOP_MLP": str(mlp)}, 4000) == 2
    server, url, secret = _server(tmp_path)
    try:
        assert jobs.request(url, "/job?worker=w&code=c0de", "wrong")[0] == 403
        assert jobs.request(url, "/job?worker=w&code=other", secret)[0] == 409
        status, body = jobs.request(url, "/job?worker=w&code=c0de", secret)
        job = json.loads(body)
        assert status == 200 and job["seats"] == jobs.seats(["m:play", "m:play_b"], job["seed"])
        assert jobs.request(url, f"/file/{job['env']['LOOP_MLP']}", secret) == (200, b"weights")
        other = json.loads(jobs.request(url, "/job?worker=v&code=c0de", secret)[1])
        assert other["seed"] != job["seed"]                               # a leased game goes to nobody else
        assert jobs.request(url, "/job?worker=u&code=c0de", secret)[0] == 204

        def send(seats, seeds):
            game = json.dumps({"lineup": seats, "seeds": seeds, "results": [[{"rank": 1}] * 16]})
            return jobs.request(url, f"/result?id={job['id']}&worker=w", secret,
                                json.dumps({"json": game, "txt": "table"}).encode())
        assert send(job["seats"][::-1], [job["seed"]])[0] == 400
        assert send(job["seats"], [job["seed"] + 1])[0] == 400
        assert not (tmp_path / "gen_001/gate" / f"seed_{job['seed']}.json").exists()
        assert send(job["seats"], [job["seed"]]) == (200, b"kept")
        assert (tmp_path / "gen_001/gate" / f"seed_{job['seed']}.txt").read_text() == "table"
        assert json.loads((tmp_path / "gen_001/gate" / f"seed_{job['seed']}.json").read_text())["seeds"] == [job["seed"]]
        assert send(job["seats"], [job["seed"]]) == (200, b"already played")
        status = json.loads(jobs.request(url, "/status", secret)[1])
        assert status["done"] == {"w": 1} and status["waiting"] == 0 and len(status["leased"]) == 1
    finally:
        server.shutdown()


def test_a_lapsed_lease_gives_the_game_to_the_next_worker(tmp_path):
    import jobs
    jobs.enqueue(tmp_path, "g", 7, 1, "m:play", {}, 10)
    server, url, secret = _server(tmp_path, lease=0)
    try:
        first = json.loads(jobs.request(url, "/job?worker=w&code=c0de", secret)[1])
        again = json.loads(jobs.request(url, "/job?worker=v&code=c0de", secret)[1])
        assert first["id"] == again["id"]
    finally:
        server.shutdown()


def test_a_worker_plays_a_queued_game_that_the_loop_then_reads(tmp_path):
    import jobs
    import loop
    import worker
    jobs.enqueue(tmp_path, "gen_001/games", 3, 1, "agents.greedy_space.play:play", {}, 10)
    server, url, secret = _server(tmp_path)
    try:
        job = {**json.loads(jobs.request(url, "/job?worker=w&code=c0de", secret)[1]), "worker": "w"}
        assert worker.play(url, secret, job) == (200, "kept")
        files = jobs.wait(tmp_path, "gen_001/games", 3, 1, poll=0)
        assert len(files) == 1 and len(loop.gained(files, "play:play", "play:play")) == 1
        assert json.loads(files[0].read_text())["lineup"] == jobs.seats(["agents.greedy_space.play:play"], 3)
    finally:
        server.shutdown()


def test_each_person_has_a_token_that_works_until_revoked_without_a_restart(tmp_path):
    import jobs
    server, url, owner = _server(tmp_path)
    try:
        ana = jobs.give(tmp_path, "ana")
        rui = jobs.give(tmp_path, "rui")
        assert len({owner, ana, rui}) == 3 and jobs.give(tmp_path, "ana") == ana
        for secret in (owner, ana, rui):
            assert jobs.request(url, "/status", secret)[0] == 200
        jobs.give(tmp_path, "ana", revoke=True)
        assert jobs.request(url, "/status", ana)[0] == 403
        assert jobs.request(url, "/status", rui)[0] == 200
    finally:
        server.shutdown()


def test_the_slots_of_one_worker_fetch_the_same_file_at_once(tmp_path, monkeypatch):
    import threading
    import time
    import jobs
    import worker
    mlp = tmp_path / "mlp.npz"
    mlp.write_bytes(os.urandom(20_000_000))      # ten MLP files (1.9 MB): long enough to write that the slots collide
    monkeypatch.setattr(worker, "CACHE", tmp_path / "cache")
    slow = jobs.request

    def request(*args, **kwargs):                # a download that takes a while, as over the network
        out = slow(*args, **kwargs)
        time.sleep(0.2)
        return out
    monkeypatch.setattr(jobs, "request", request)
    server, url, secret = _server(tmp_path)
    try:
        sha = jobs.sha256(mlp)
        jobs.enqueue(tmp_path, "g", 1, 1, "m:play", {"LOOP_MLP": str(mlp)}, 10)
        got, errors = [], []

        def one():
            try:
                got.append(worker.fetch(url, secret, sha).read_bytes())
            except Exception as e:               # noqa: BLE001 -- the test counts every failure of a slot
                errors.append(e)
        threads = [threading.Thread(target=one) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [] and got == [mlp.read_bytes()] * 8
    finally:
        server.shutdown()


def test_the_code_a_worker_must_match_is_what_a_game_runs_not_the_loop_around_it(tmp_path):
    import shutil
    import jobs
    for folder in ("tron", "agents"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "x.py").write_text("x = 1\n")
    loopdir = tmp_path / "experiments" / HERE.name
    loopdir.mkdir(parents=True)
    for name in ("agent.py", "worker.py", "jobs.py", "loop.py"):
        (loopdir / name).write_text(f"# {name}\n")
    before = jobs.code_hash(tmp_path)
    for name in ("worker.py", "jobs.py", "loop.py"):
        (loopdir / name).write_text("# fixed\n")
    assert jobs.code_hash(tmp_path) == before
    (loopdir / "agent.py").write_text("# another seat\n")
    assert jobs.code_hash(tmp_path) != before


def test_a_game_given_back_goes_to_the_next_worker_at_once_and_only_its_holder_can_give_it(tmp_path):
    import jobs
    import worker
    jobs.enqueue(tmp_path, "g", 7, 1, "m:play", {}, 10)
    server, url, secret = _server(tmp_path)
    try:
        job = json.loads(jobs.request(url, "/job?worker=w%2F0&code=c0de", secret)[1])
        assert jobs.request(url, "/job?worker=v&code=c0de", secret)[0] == 204
        assert jobs.request(url, f"/release?id={job['id']}&worker=v", secret, b"") == (200, b"not yours")
        assert jobs.request(url, "/job?worker=v&code=c0de", secret)[0] == 204
        worker.PLAYING["w/0"] = job["id"]
        worker.release_all(url, secret)
        again = json.loads(jobs.request(url, "/job?worker=v&code=c0de", secret)[1])
        assert again["id"] == job["id"]
    finally:
        worker.PLAYING.clear()
        server.shutdown()


def test_a_second_stop_signal_during_the_release_does_not_keep_the_game(tmp_path, monkeypatch):
    import signal
    import jobs
    import worker
    jobs.enqueue(tmp_path, "g", 7, 1, "m:play", {}, 10)
    server, url, secret = _server(tmp_path)
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    real = jobs.request
    def stopped_again(*a, **k):                         # systemd's (or a second Ctrl-C's) signal mid-release
        os.kill(os.getpid(), signal.SIGTERM)
        return real(*a, **k)
    try:
        job = json.loads(jobs.request(url, "/job?worker=w%2F0&code=c0de", secret)[1])
        worker.PLAYING["w/0"] = job["id"]
        signal.signal(signal.SIGTERM, worker._interrupt)
        monkeypatch.setattr(jobs, "request", stopped_again)
        worker.give_back(url, secret)
        monkeypatch.setattr(jobs, "request", real)
        assert json.loads(jobs.request(url, "/job?worker=v&code=c0de", secret)[1])["id"] == job["id"]
    finally:
        signal.signal(signal.SIGTERM, before[0]); signal.signal(signal.SIGINT, before[1])
        worker.PLAYING.clear()
        server.shutdown()


def test_labels_and_children_run_in_worker_processes_under_numbas_openmp_layer(tmp_path):
    """The desktop's Numba threads with OpenMP, which kills a process forked after it started (23 Nov: generation 2's
    labels died there); the workers are spawned, not forked."""
    from agents.mcts import sharp
    g = tmp_path / "games"
    g.mkdir()
    for s in (7, 8):
        (g / f"seed_{s}.json").write_text(json.dumps(_game(seed=s)))
    env = {**os.environ, "PYTHONPATH": str(REPO), "NUMBA_THREADING_LAYER": "omp", "NUMBA_NUM_THREADS": "2",
           "FOVEA_LAYOUT": "u4"}
    games = [str(g / "seed_7.json"), str(g / "seed_8.json")]
    done = subprocess.run([sys.executable, str(HERE / "label.py"), str(sharp.WEIGHTS), str(tmp_path / "shards"),
                           *games, "--per-game", "2", "--iterations", "20", "--workers", "2"],
                          env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    shards = sorted((tmp_path / "shards").glob("*.npz"))
    assert len(shards) >= 2
    done = subprocess.run([sys.executable, str(HERE / "children.py"), str(tmp_path / "cs"), str(tmp_path / "cf"),
                           *map(str, shards), "--workers", "2"], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]


def test_an_edit_of_the_settings_takes_effect_at_the_next_generation(tmp_path):
    import loop
    assert loop.settings(tmp_path)["selfplay"] == loop.DEFAULTS["selfplay"]
    cfg = json.loads((tmp_path / "loop.json").read_text())
    (tmp_path / "loop.json").write_text(json.dumps({**cfg, "selfplay": 120}))
    assert loop.settings(tmp_path)["selfplay"] == 120


def test_a_game_that_fails_goes_back_at_once_and_a_slot_failing_again_and_again_stops(tmp_path, monkeypatch):
    """24 Nov: a teammate's Mac failed every game; the slot kept each failed game for the lease's 8 hours and took the
    next one, so four slots held 88 games and the others waited."""
    import threading
    import jobs
    import worker
    jobs.enqueue(tmp_path, "g", 7, 5, "m:play", {}, 10)
    server, url, secret = _server(tmp_path)
    def broken(*a, **k):
        raise RuntimeError("game failed: no such module")
    monkeypatch.setattr(worker, "play", broken)
    monkeypatch.setattr(worker, "FAIL_WAIT", 0)
    stop = threading.Event()
    try:
        t = threading.Thread(target=worker.slot, args=(url, secret, "w/0", "c0de", stop, sys.executable), daemon=True)
        t.start()
        t.join(timeout=20)
        assert not t.is_alive()                                     # it gave up on its own
        taken = {json.loads(jobs.request(url, "/job?worker=v&code=c0de", secret)[1])["id"] for _ in range(5)}
        assert len(taken) == 5                                      # every game is free for the next worker
    finally:
        stop.set()
        server.shutdown()


def test_once_a_stop_signal_is_taken_further_ones_are_ignored():
    """24 Nov: systemd's stop reached the worker twice; the second interrupted the first's handling before the games
    were given back, so the laptop kept 14 of them."""
    import signal
    import worker
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGTERM, worker._interrupt)
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(100):
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        os.kill(os.getpid(), signal.SIGTERM)                # a second one: ignored, nothing raised
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)
    finally:
        signal.signal(signal.SIGTERM, before[0]); signal.signal(signal.SIGINT, before[1])
