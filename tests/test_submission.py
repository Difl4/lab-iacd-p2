"""What the tournament takes (project statement, sections 4 and 5): play.py at the repository root, called with
play(board, position, opponent_heads), and packages.txt with the extra Nix packages."""

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUBMITTED = "agents.mcts.sharp"         # the internal competition's winner (experiments/2026-11-20-root-prior)


def test_the_root_play_is_the_submitted_agent():
    import play
    assert play.play.__module__ == SUBMITTED


def test_the_root_play_answers_the_exact_call_in_time():
    import play
    from tron.engine import TronGame
    game = TronGame(n_riders=17, size=128, seed=3)
    board, position, opponents = game.observation(0)
    assert board.shape == (128, 128) and len(position) == 3 and len(opponents) == 16
    board = np.asarray(board, dtype=np.int64)          # the staff's announcement: shape (128, 128), dtype int64
    before = board.copy()
    start = time.perf_counter()
    move = play.play(board, tuple(position), [tuple(o) for o in opponents])
    assert move in ("forward", "left", "right") and time.perf_counter() - start < 1.0
    assert (board == before).all()                     # the caller's board is left as it was


def test_the_root_play_searches_one_shared_tree_from_the_sharpened_root_prior():
    """The submitted seat: every core works on one tree (play.shared_on's search), and a game's first root holds
    the net's and the foveated MLP's priors blended at the opening strength (sharp.K_OPEN)."""
    import play
    from agents.mcts import fovea_root, sharp
    from agents.mcts import play as P
    from agents.mcts.optimized import nb_net_input, nb_net_policy
    from tron.encoding import from_protocol
    from tron.engine import TronGame
    game = TronGame(n_riders=16, size=128, seed=5)
    obs = game.observation(0)
    play.play(*obs)
    tree = P._forest["trees"]
    assert tree[0].shape[:2] == (1, P.threads() * P.CAPACITY)
    b, heads, heading, alive = from_protocol(*obs)
    w, crop = P.net("MCTS_NET")[:2]
    p_net = nb_net_policy(w, nb_net_input(b, heads, heading, alive, 0, crop))
    x = fovea_root.inputs(b, heads, heading, alive, 0, nb_net_input(b, heads, heading, alive, 0, fovea_root.CROP))
    want = fovea_root.blend(p_net, fovea_root.policy(sharp.weights(), x), sharp.K_OPEN)
    assert np.allclose(tree[5][0, 0], want, atol=1e-6)


def test_packages_txt_names_nix_python_packages_and_numba():
    lines = [line.strip() for line in (ROOT / "packages.txt").read_text().splitlines() if line.strip()]
    assert lines and all(line.startswith("python313Packages.") for line in lines)
    assert "python313Packages.numba" in lines


_NO_COMPILE = r'''
import json, sys
import numpy as np
import play
import agents.mcts.optimized as O
from tron.engine import TronGame
dispatchers = {n: f for m in (O,) for n, f in vars(m).items() if hasattr(f, "signatures")}
if not dispatchers:
    print(json.dumps({"skip": "no numba"})); sys.exit()
before = {n: len(f.signatures) for n, f in dispatchers.items()}
play.play(*TronGame(n_riders=17, size=128, seed=11).observation(0))         # open play: the net search
board = np.ones((128, 128), np.uint8)
board[40:50, 40:50] = 0                                                       # our rider alone in 100 cells
board[90:100, 90:100] = 0
board[45, 45] = board[95, 95] = 1
play.play(board, (45, 45, "north"), [(95, 95, "south")])                      # sealed off: the fill
play.play(*TronGame(n_riders=17, size=128, seed=12).observation(5))         # a new game
grown = {n: len(f.signatures) - before[n] for n, f in dispatchers.items() if len(f.signatures) != before[n]}
print(json.dumps({"compiled_during_moves": grown}))
'''


def test_the_default_agent_compiles_nothing_after_import():
    """Everything a tournament move can need is compiled at import (a compile inside a move is a timeout).
    Checked in a fresh interpreter, so no other test has compiled anything first."""
    import json
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if not k.startswith("MCTS_")}
    out = subprocess.run([sys.executable, "-c", _NO_COMPILE], cwd=ROOT, env={**env, "PYTHONPATH": str(ROOT)},
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    if "skip" in result:
        import pytest
        pytest.skip(result["skip"])
    assert result["compiled_during_moves"] == {}


def test_the_import_compiles_only_what_the_default_agent_uses():
    """The cold first import compiles; the search without a net and the alone policy (no opponent alive: the
    game is over) are not the default agent's, so they are left until something asks for them."""
    import json
    import os
    import subprocess
    import sys
    code = ("import json, play, agents.mcts.optimized as O\n"
            "print(json.dumps({n: len(getattr(O, n).signatures) for n in ('nb_forest_search', 'nb_policy')"
            " if hasattr(getattr(O, n), 'signatures')}))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MCTS_")}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**env, "PYTHONPATH": str(ROOT)},
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    compiled = json.loads(out.stdout.strip().splitlines()[-1])
    assert compiled == {} or all(v == 0 for v in compiled.values()), compiled
