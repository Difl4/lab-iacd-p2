"""The weighted leaf (optimized.nb_weighted_counts, agents.mcts.cell_weights): at the starting parameters it is the
territory leaf exactly, so an evolution of the weights starts from the deployed agent."""
import os
import subprocess
import sys

import numpy as np

from agents.mcts import cell_weights as C
from agents.mcts.optimized import nb_weighted_counts
from agents.voronoi_greedy.play import play as voronoi
from tron.engine import TronGame
from tron.encoding import from_protocol
from tron.optimized.features import nb_territory


def _positions(n_games=4, turns=160, every=8):
    out = []
    for seed in range(n_games):
        g = TronGame(16, 128, seed=seed)
        for t in range(turns):
            if g.over or not g.riders[0].alive:
                break
            if t % every == 0:
                out.append(from_protocol(*g.observation(0)))
            g.step({r.index: voronoi(*g.observation(r.index)) for r in g.alive})
    return out


def test_start_tables_are_the_territory_rule():
    w0, w1, w2 = C.tables(C.START, 0.3)
    assert (w0 == 1).all() and (w1[:, 1:] == 1).all() and (w2[:, 1:] == 0).all()
    assert (w1[:, 0] == 0).all() and (w2[:, 0] == 0).all()


def test_start_counts_equal_the_territory_counts():
    w = C.tables(C.START, 0.3); n = 0
    for b, heads, heading, alive in _positions():
        got = nb_weighted_counts(b, heads, alive, *w)
        want = nb_territory(b, heads, alive)
        assert np.array_equal(got, want.astype(np.float64)), (got - want)
        n += 1
    assert n >= 60


def test_other_parameters_move_cells_between_riders_and_keep_the_total_without_discount():
    w_start, w_soft = C.tables(C.START, 0.3), C.tables((0.6, 0.0, 0.0, 0.0), 0.3)
    changed = 0
    for b, heads, heading, alive in _positions(2):
        a, s = nb_weighted_counts(b, heads, alive, *w_start), nb_weighted_counts(b, heads, alive, *w_soft)
        changed += not np.allclose(a, s)
        ties = 0     # with kappa 0 every reached cell adds 1 in total, ties included once alpha > 0
        assert s.sum() >= a.sum() - 1e-9
    assert changed >= 10


_MOVES = """
import os, sys, json
os.environ.update(MCTS_THREADS="1", MCTS_ITERATIONS="300", MCTS_SHARED="1")
if sys.argv[1] == "weighted":
    os.environ["MCTS_LEAF"] = "weighted"
from tron.engine import TronGame
from agents.mcts.sharp import play
from agents.voronoi_greedy.play import play as voronoi
g = TronGame(16, 128, seed=5); out = []
for t in range(12):
    out.append(play(*g.observation(0)))
    g.step({r.index: voronoi(*g.observation(r.index)) for r in g.alive})
print(json.dumps(out))
"""


def test_at_the_start_the_agent_plays_the_territory_agents_moves():
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    res = [subprocess.run([sys.executable, "-c", _MOVES, leaf], capture_output=True, text=True, env=env, timeout=900)
           for leaf in ("territory", "weighted")]
    for r in res:
        assert r.returncode == 0, r.stderr[-2000:]
    a, b = (r.stdout.strip().splitlines()[-1] for r in res)
    assert a == b
