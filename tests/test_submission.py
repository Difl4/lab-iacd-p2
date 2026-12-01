"""What the tournament takes (project statement, sections 4 and 5): play.py at the repository root, called with
play(board, position, opponent_heads), and packages.txt with the extra Nix packages. play.py imports only
submission/, the agent released by tron.release with its compiled code: nothing merged into tron/, agents/ or
experiments/ reaches the tournament until the next release (25 Nov: a merge left the compiled code stale and the
tournament's worker did not answer within its 30 s)."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tron.engine import MOVE_LIMIT_S

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
SUBMITTED = "submission.agents.mcts.sharp_exploit"   # sharp with the opponents predicted (experiments/2026-12-01-exploit)


def fresh(code, **env):
    """The last line of `code`'s output, run in a fresh interpreter at the root, no MCTS_* settings of this shell."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MCTS_", "TRON_NUMBA"))}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**clean, "PYTHONPATH": str(ROOT), **env},
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.strip().splitlines()[-1]


def test_the_root_play_is_the_released_agent():
    import play
    assert play.play.__module__ == SUBMITTED
    record = json.loads((SUB / "RELEASE.json").read_text())
    assert record["entry"] == "agents.mcts.sharp_exploit:play"


_SEALED = r'''
import builtins, io, json, os, sys
import numpy as np
root = os.getcwd()
read = set()
_open, _load = builtins.open, np.load
def opened(f, *a, **k):
    if isinstance(f, (str, bytes, os.PathLike)): read.add(os.path.abspath(os.fsdecode(f)))   # not descriptors (torch)
    return _open(f, *a, **k)
def loaded(f, *a, **k):
    read.add(os.path.abspath(str(f))); return _load(f, *a, **k)
builtins.open = io.open = opened
np.load = loaded
before = {m for m, v in sys.modules.items() if getattr(v, "__file__", None)}
import play
from submission.tron.engine import TronGame
play.play(*TronGame(n_riders=17, size=128, seed=11).observation(0))         # open play: the net search
board = np.ones((128, 128), np.int64)
board[40:50, 40:50] = 0                                                       # our rider alone in 100 cells
board[90:100, 90:100] = 0
board[45, 45] = board[95, 95] = 1
play.play(board, (45, 45, "north"), [(95, 95, "south")])                      # sealed off: the fill
files = [v.__file__ for m, v in list(sys.modules.items()) if m not in before and getattr(v, "__file__", None)]
print(json.dumps({"modules": sorted(os.path.relpath(f, root) for f in files if f.startswith(root + os.sep)),
                  "read": sorted(os.path.relpath(f, root) for f in read if f.startswith(root + os.sep))}))
'''


def test_the_root_play_loads_nothing_from_outside_submission():
    """Every module of this repository and every file the agent loads, playing open and sealed off, is in submission/
    (the root play.py aside): development code cannot change what plays."""
    used = json.loads(fresh(_SEALED, MCTS_ITERATIONS="50"))
    assert "submission/agents/mcts/optimized.py" in used["modules"]
    outside = [m for m in used["modules"] + used["read"] if m != "play.py" and not m.startswith("submission/")]
    assert outside == []


def test_submission_is_as_released():
    """submission/ is written by tron.release only: every file it recorded, unchanged, and no other."""
    record = json.loads((SUB / "RELEASE.json").read_text())
    files = {p.relative_to(SUB).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(SUB.rglob("*")) if p.is_file() and "__pycache__" not in p.parts
             and ".numba_cache" not in p.parts and p.name != "RELEASE.json"}
    assert len(record["files"]) >= 20 and files == record["files"]


def test_the_submission_imports_from_its_shipped_cache_without_compiling(tmp_path):
    """A machine that has never compiled our code (the tournament's: an empty .numba_cache) loads the compiled code
    from submission/shipped_cache/ instead of compiling it (77 s on 22 Nov, 38 s on 25 Nov, against 30 s)."""
    from submission.tron.optimized._jit import cache_name
    assert (SUB / "shipped_cache" / cache_name()).is_dir(), "no compiled code for this Numba: python -m tron.release"
    env = {**os.environ, "TRON_NUMBA_CACHE_ROOT": str(tmp_path), "NUMBA_DEBUG_CACHE": "1"}
    env.pop("TRON_NUMBA_SHIPPED_ROOT", None)
    env.pop("TRON_NUMBA_SOURCES", None)
    out = subprocess.run([sys.executable, "-c", "import play"], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("data loaded") >= 10                 # the searches, really loaded
    assert "data saved" not in out.stdout                         # and none compiled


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
    assert move in ("forward", "left", "right") and time.perf_counter() - start < MOVE_LIMIT_S
    assert (board == before).all()                     # the caller's board is left as it was


def test_the_root_play_searches_one_shared_tree_from_the_sharpened_root_prior():
    """The submitted seat: every core works on one tree (play.shared_on's search), and a game's first root holds
    the net's and the foveated MLP's priors blended at the opening strength (sharp.K_OPEN)."""
    import play
    from submission.agents.mcts import fovea_root, sharp
    from submission.agents.mcts import play as P
    from submission.agents.mcts.optimized import nb_net_input, nb_net_policy
    from submission.tron.encoding import from_protocol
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


def test_a_submitted_move_uses_the_staffs_1_5_s_and_stays_inside_it(monkeypatch):
    """The staff raised the move limit from 1 s to 1.5 s (announcement of 23 Nov 2026, from the 24 Nov results): a
    move searches until just before it, through the exact three-argument entry point."""
    import play
    from tron.engine import TronGame, think
    monkeypatch.delenv("MCTS_ITERATIONS", raising=False)
    monkeypatch.delenv("MCTS_BUDGET_S", raising=False)
    game = TronGame(n_riders=16, size=128, seed=31)
    play.play(*game.observation(0))                               # the first call settles the clock
    move, elapsed = think(play.play, game.observation(1), timeout=1.5)
    assert move in ("forward", "left", "right") and 1.3 < elapsed < 1.5


def test_packages_txt_names_nix_python_packages_and_numba():
    lines = [line.strip() for line in (ROOT / "packages.txt").read_text().splitlines() if line.strip()]
    assert lines and all(line.startswith("python313Packages.") for line in lines)
    assert "python313Packages.numba" in lines


_NO_COMPILE = r'''
import json, sys
import numpy as np
import play
import submission.agents.mcts.optimized as O
from submission.tron.engine import TronGame
dispatchers = {n: f for n, f in vars(O).items() if hasattr(f, "signatures")}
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


def test_the_submission_compiles_nothing_after_import():
    """Everything a tournament move can need is compiled at import (a compile inside a move is a timeout).
    Checked in a fresh interpreter, so no other test has compiled anything first."""
    result = json.loads(fresh(_NO_COMPILE))
    if "skip" in result:
        import pytest
        pytest.skip(result["skip"])
    assert result["compiled_during_moves"] == {}


def test_the_submission_imports_compile_only_what_it_uses():
    """The search without a net and the alone policy (no opponent alive: the game is over) are not the submitted
    agent's, so the import leaves them uncompiled."""
    code = ("import json, play, submission.agents.mcts.optimized as O\n"
            "print(json.dumps({n: len(getattr(O, n).signatures) for n in ('nb_forest_search', 'nb_policy')"
            " if hasattr(getattr(O, n), 'signatures')}))")
    compiled = json.loads(fresh(code))
    assert compiled == {} or all(v == 0 for v in compiled.values()), compiled
