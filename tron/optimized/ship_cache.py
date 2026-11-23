"""Build `shipped_cache/<hash>-numba<version>/`: the compiled code the submission loads on a machine that has never
compiled it.

Run after the last edit of a commit that changes any source file (the hash covers them all), with every interpreter
whose Numba the tournament may have (Nix's python313Packages.numba: 0.61.0 in nixos-25.05, 0.63.1 in 25.11 and 26.05,
0.67.0 in unstable on 23 Nov 2026); Numba reads no other version's cache:
    python -m tron.optimized.ship_cache [other/python ...]
Each imports play.py in a fresh interpreter with an empty cache and plays its first moves through the three-argument
entry point; what was compiled is kept, and folders of older sources are removed.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PLAY = """
from tron.engine import TronGame, think
from tron.optimized._jit import cache_name
import play
game = TronGame(n_riders=16, size=128, max_turns=2000, seed=0)
for _ in range(3):
    game.step({r.index: think(play.play, game.observation(r.index))[0] or "forward" for r in game.alive[:1]} |
              {r.index: "forward" for r in game.alive[1:]})
print(cache_name())
"""


def build(python, root=ROOT):
    """Compile with this interpreter into shipped_cache/; the folder written."""
    shipped = root / "shipped_cache"
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "TRON_NUMBA_CACHE_ROOT": tmp, "TRON_NUMBA_SHIPPED_ROOT": str(Path(tmp) / "none")}
        out = subprocess.run([python, "-c", PLAY], cwd=root, env=env, check=True, capture_output=True, text=True)
        name = out.stdout.split()[-1]
        shutil.rmtree(shipped / name, ignore_errors=True)
        shutil.copytree(Path(tmp) / name, shipped / name)
    return shipped / name


def main(pythons, root=ROOT):
    built = [build(p, root) for p in pythons]
    current = {b.name.split("-")[0] for b in built}
    for old in (root / "shipped_cache").iterdir():
        if old.name.split("-")[0] not in current:
            shutil.rmtree(old)
    return built


if __name__ == "__main__":
    for folder in main([sys.executable, *sys.argv[1:]]):
        print(folder)
