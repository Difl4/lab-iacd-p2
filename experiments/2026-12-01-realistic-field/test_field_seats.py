"""field_seats: every minimax clock at FIELD_FRACTION of 1.5 s; each MCTS seat's settings (leaf, rank weight, root
prior, CNN weights, budget scale = fraction x cost share) reach its own call and do not leak into the next; 15 distinct
opponents."""
import json, os, sys


def test_clocks_and_seats(monkeypatch):
    monkeypatch.setenv("FIELD_FRACTION", "0.25")
    import field_seats as S
    import agents.mm_paranoid_all.search as base, agents.mm_paranoid.search as par, agents.mm_iterative.search as it
    import agents.mm_table.clock as clock, agents.mm_delay_loss.search as dl
    assert dl.TIME_LIMIT == 0.35
    assert base.TIME_LIMIT == par.TIME_LIMIT == it.TIME_LIMIT == 0.35 and clock.LIMIT_S == 0.375
    assert not {s.split(":")[-1] for s in S.FIELD} & set(S.SEATS)          # no field seat is a test variant
    assert len(set(S.FIELD)) == 15
    seen = []
    def spy(board, position, opponent_heads):
        from agents.mcts import play as P
        seen.append((os.environ["MCTS_LEAF"], P.knobs()["rank_weight"], os.environ["ROOT_PRIOR"], os.environ["MCTS_TRAIL_WEIGHTS"],
                     json.load(open(os.environ["MCTS_BUDGET_MODEL"]))["scale"]))
        return "forward"
    monkeypatch.setattr(S.sharp, "play", spy); monkeypatch.setattr(S.guided, "play", spy)
    for seat in (S.deployed, S.life, S.guided_old, S.guided_new, S.rw75, S.taught, S.deployed):
        seat(None, None, None)
    d, l, go, gn, rw, ta, d2 = seen
    assert d == d2 and d[0] == "territory" and d[1] == 0.5 and d[4] == 0.25 and d[2].endswith("fovea_u4_drift.npz")
    assert l[0] == "life" and abs(l[4] - 0.25 * 0.636) < 1e-12
    assert go[3].endswith("trail_recent16.npz") and gn[3].endswith("trail_r18_25.npz") and abs(gn[4] - 0.25 * 0.937) < 1e-12
    assert rw[1] == 0.75 and ta[2].endswith("teach_pun.npz")
    assert "MCTS_BUDGET_MODEL" not in os.environ and "agents.mcts.guided" in sys.modules


def test_named_field_clocks(monkeypatch):
    """The named field: 15 distinct team seats; each seat's move takes about its own clock (heuristics fast) and the
    shared clocks are restored after every call."""
    import time
    monkeypatch.setenv("FIELD_FRACTION", "0.25"); monkeypatch.setenv("MCTS_THREADS", "1")
    import field_seats as S
    import agents.mm_paranoid_all.search as base, agents.mm_table.clock as clock
    from tron.engine import TronGame
    assert len(set(S.FIELD)) == 15 and set(S.NAMED.values()) == set(S.TARGET)
    g = TronGame(16, 128, seed=8)
    before = (base.TIME_LIMIT, clock.LIMIT_S)
    for seat, team in S.NAMED.items():
        agent, arg = S.TEAMS[team]
        if agent == "mcts":
            continue                                       # its budget is tested by test_clocks_and_seats' mechanism
        fn = getattr(S, seat.split(":")[1])
        t = time.perf_counter(); fn(*g.observation(0)); dt = time.perf_counter() - t
        assert (base.TIME_LIMIT, clock.LIMIT_S) == before, team
        limit = 1.0 if agent in ("hybrid", "clone") else (arg or 0.05) + 0.25    # network seats: the CNN (CPU here, GPU in play) and its first load
        assert dt < limit, (team, agent, arg, dt)


def test_team_seats_carry_their_fill_profile():
    import numpy as np
    import field_seats as S
    for seat, team in S.NAMED.items():
        obj = getattr(S, seat.split(":")[1])
        draws = [obj.fill_efficiency(np.random.default_rng(k)) for k in range(200)]
        assert set(draws) <= set(S.PROFILE[team]) and len(set(draws)) > 1, team
    assert not hasattr(S.deployed, "fill_efficiency")


def test_exploit_seat_is_the_deployed_agent_when_nobody_is_labelled():
    """Without labelled riders the exploit seat passes no steer maps: the same moves as the deployed seat over a game's
    opening turns (nobody can be labelled before 6 informative agreements). Each seat in its own process: seats of one
    process share the search module's state (tree reuse by head position), so they are not independent there."""
    import subprocess, sys, os
    code = """
import os, sys
os.environ.update(FIELD_FRACTION="0.25", MCTS_THREADS="1")
import field_seats as S
from tron.engine import TronGame
from agents.greedy_space.play import play as gs
seat = getattr(S, sys.argv[1]); g = TronGame(16, 128, seed=12); out = []
for t in range(5):
    out.append(seat(*g.observation(0)))
    g.step({r.index: gs(*g.observation(r.index)) for r in g.alive})
print(",".join(out), getattr(seat, "stats", {}).get("labelled_moves", 0))
"""
    res = [subprocess.run([sys.executable, "-c", code, s], capture_output=True, text=True, env=dict(os.environ)) for s in ("deployed", "exploit")]
    for r in res:
        assert r.returncode == 0, r.stderr[-1500:]
    (dm, _), (em, labs) = [r.stdout.strip().splitlines()[-1].split() for r in res]
    assert dm == em and labs == "0", (dm, em, labs)


def test_vg_mix_seats_are_as_predictable_as_their_team():
    """aarv / por-definir stand-ins agree with voronoi_greedy on informative moves about as often as the real teams
    (REAL_VG, +-0.12): pure voronoi seats overstated what an exploit can read in this field."""
    import field_seats as S
    from tron.engine import TronGame
    from agents.voronoi_greedy.play import play as vg
    from agents.greedy_space.play import play as gs
    for team in S.VG_MIX:
        seat = S.Hybrid(team); agree = n = 0
        for seed in range(6):
            g = TronGame(16, 128, seed=seed)
            for t in range(150):
                if not g.riders[1].alive:
                    break
                obs = g.observation(1); m = seat(*obs); v = vg(*obs)
                if m != "forward" or v != "forward":
                    agree += m == v; n += 1
                moves = {r.index: gs(*g.observation(r.index)) for r in g.alive if r.index != 1}
                moves[1] = m; g.step(moves)
        assert n >= 60 and abs(agree / n - S.REAL_VG[team]) <= 0.12, (team, agree, n)
