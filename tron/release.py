"""Release an agent into submission/, the only code the tournament runs (play.py at the root imports it).

    python -m tron.release agents.mcts.sharp:play [python ...]

Development (tron/, agents/, experiments/) never reaches the tournament on its own: a merge there changes nothing
the tournament loads. A release copies, at one commit, every module and data file the agent uses, its imports
rewritten to submission.*, and builds its compiled code (shipped_cache/, one folder per Numba: each `python` given,
this one first; the tournament's Nix python313Packages.numba is 0.61.0 in nixos-25.05, 0.63.1 in 25.11 and 26.05,
0.67.0 in unstable, 25 Nov 2026). It refuses to finish unless the copy plays as its source and a fresh copy loads without compiling.

What the agent uses is found by playing it: a whole small game (the open board, the sealed-off fill, the end) and the
first move of a full-size one, recording the modules imported from this repository and the files read.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = "submission"
PACKAGES = ("tron", "agents")
IMPORT = re.compile(r"^(\s*)(from|import)(\s+)(tron|agents)(?=[.\s]|$)", re.M)

_TRACE = r'''
import builtins, importlib, io, json, os, sys
import numpy as np
root = os.getcwd()
read = set()
_open, _load = builtins.open, np.load
def note(f):
    if not isinstance(f, (str, bytes, os.PathLike)):     # a descriptor (torch opens some at import): no file
        return
    s = os.path.abspath(os.fsdecode(f))
    if s.startswith(root + os.sep):
        read.add(os.path.relpath(s, root))
def opened(f, *a, **k):
    note(f); return _open(f, *a, **k)
def loaded(f, *a, **k):
    note(f); return _load(f, *a, **k)
builtins.open = io.open = opened
np.load = loaded
module, name = sys.argv[1].split(":")
play = getattr(importlib.import_module(module), name)
from tron.engine import TronGame, think
game = TronGame(n_riders=4, size=128, max_turns=2000, seed=7)
while not game.over:
    game.step({r.index: think(play, game.observation(r.index), timeout=60)[0] or "forward" for r in game.alive})
play(*TronGame(n_riders=16, size=128, seed=8).observation(0))
files = sorted(m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None))
print(json.dumps({"modules": [os.path.relpath(f, root) for f in files if f.startswith(root + os.sep)],
                  "files": sorted(f for f in read if not f.endswith(".py") and "numba_cache" not in f
                                  and "shipped_cache" not in f)}))
'''

_MOVES = r'''
import importlib, json, sys
module, name = sys.argv[1].split(":")
play = getattr(importlib.import_module(module), name)
from {engine} import TronGame
moves = []
for seed in (21, 22, 23):
    game = TronGame(n_riders=16, size=128, seed=seed)
    for _ in range(4):
        obs = game.observation(0)
        moves.append(play(*obs))
        game.step({{r.index: (moves[-1] if r.index == 0 else "forward") for r in game.alive}})
        if game.over or not game.alive or game.alive[0].index != 0:
            break
print(json.dumps(moves))
'''

_BUILD = r'''
import sys
from submission.tron.engine import TronGame, think
from submission.tron.optimized._jit import cache_name
from submission.play import play
game = TronGame(n_riders=16, size=128, max_turns=2000, seed=0)
for _ in range(3):
    game.step({r.index: think(play, game.observation(r.index))[0] or "forward" for r in game.alive[:1]} |
              {r.index: "forward" for r in game.alive[1:]})
print(cache_name())
'''


def run(python, code, *args, env=None, timeout=3600):
    out = subprocess.run([python, "-c", code, *args], cwd=ROOT, env={**os.environ, **(env or {})},
                         capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise SystemExit(f"release: {python} failed:\n{out.stderr[-3000:]}")
    return out.stdout.strip().splitlines()[-1]


def trace(entry, python=sys.executable):
    """The repository modules the agent imports and the files it reads, playing as it plays."""
    return json.loads(run(python, _TRACE, entry, env={"MCTS_ITERATIONS": "50"}))


def rewrite(source):
    """The module's imports of tron and agents made imports of the copies in submission/."""
    return IMPORT.sub(lambda m: f"{m[1]}{m[2]}{m[3]}{OUT}.{m[4]}", source)


def copy(entry, used, out):
    """submission/ from scratch: the used modules (rewritten), their packages' __init__.py, the data files, and a
    play.py exporting the entry as play."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    (out / "__init__.py").write_text('"""The submitted agent: written by python -m tron.release, never by hand."""\n')
    modules = {m for m in used["modules"] if m.split("/")[0] in PACKAGES}
    for m in list(modules):
        for parent in Path(m).parents[:-1]:
            modules.add(str(parent / "__init__.py"))
    for m in sorted(modules):
        dest = out / m
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rewrite((ROOT / m).read_text()))
    for f in used["files"]:
        dest = out / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest)
    module, name = entry.split(":")
    (out / "play.py").write_text(f'"""The tournament\'s play(board, position, opponent_heads): {entry}, released."""\n\n'
                                 f"from {OUT}.{module} import {name} as play  # noqa: F401\n")


def build(pythons, out):
    """shipped_cache/ for each interpreter's Numba, compiled from an empty cache."""
    shutil.rmtree(out / "shipped_cache", ignore_errors=True)
    names = []
    for python in pythons:
        with tempfile.TemporaryDirectory() as tmp:
            name = run(python, _BUILD, env={"TRON_NUMBA_CACHE_ROOT": tmp,
                                            "TRON_NUMBA_SHIPPED_ROOT": str(Path(tmp) / "none")})
            shutil.copytree(Path(tmp) / name, out / "shipped_cache" / name)
            names.append(name)
    return names


def files_of(out):
    """Every file of the release but its record, with its SHA-256."""
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file() and "__pycache__" not in p.parts
            and ".numba_cache" not in p.parts and p.name != "RELEASE.json"}


def verify(entry, pythons, out):
    """The copy plays as its source (one worker and pinned iterations make the search deterministic), and every
    interpreter's fresh copy loads the compiled code instead of compiling it."""
    pinned = {"MCTS_THREADS": "1", "MCTS_ITERATIONS": "200"}
    module, name = entry.split(":")
    want = run(pythons[0], _MOVES.format(engine="tron.engine"), entry, env=pinned)
    got = run(pythons[0], _MOVES.format(engine=f"{OUT}.tron.engine"), f"{OUT}.{module}:{name}", env=pinned)
    if want != got:
        raise SystemExit(f"release: the copy plays {got}, its source {want}")
    for python in pythons:
        with tempfile.TemporaryDirectory() as tmp:
            out_ = subprocess.run([python, "-c", "import play"], cwd=ROOT, capture_output=True, text=True,
                                  env={**os.environ, "TRON_NUMBA_CACHE_ROOT": tmp, "NUMBA_DEBUG_CACHE": "1"},
                                  timeout=600)
            if out_.returncode != 0 or "data saved" in out_.stdout or out_.stdout.count("data loaded") < 10:
                raise SystemExit(f"release: {python} compiles at import:\n{out_.stderr[-2000:]}")


def commit():
    """(HEAD, whether tron/ or agents/ differ from it): the commit holds the released source only when clean."""
    try:
        git = ["git", "-C", str(ROOT)]
        head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--", *PACKAGES], capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, True


def release(entry, pythons, root=ROOT):
    out = root / OUT
    used = trace(entry, pythons[0])
    copy(entry, used, out)
    names = build(pythons, out)
    verify(entry, pythons, out)
    head, dirty = commit()
    record = {"entry": entry, "commit": head, "dirty": dirty, "released": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "caches": names, "files": files_of(out)}
    (out / "RELEASE.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("entry", help="module:function, e.g. agents.mcts.sharp:play")
    ap.add_argument("python", nargs="*", help="other interpreters, one per Numba the tournament may have")
    a = ap.parse_args()
    record = release(a.entry, [sys.executable, *a.python])
    print(f"released {record['entry']} at {record['commit']}: {len(record['files'])} files, caches {record['caches']}")


if __name__ == "__main__":
    main()
