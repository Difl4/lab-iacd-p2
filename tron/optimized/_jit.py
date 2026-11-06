"""The only place Numba is imported.

Compiled functions are cached on disk in `.numba_cache/<hash>/` at the repository root, where the
hash covers the content of every source file under tron/, agents/ and experiments/: an edit anywhere
starts a new cache, so no caller keeps the old compiled body of a function it calls. When that folder
cannot be written, everything compiles in memory and nothing is written at all. Set
TRON_NUMBA_CACHE=0 to compile in memory anyway.
"""

import functools
import hashlib
import os
from pathlib import Path

import numba
from numba import njit as _njit
from numba import prange


def _root():
    return Path(__file__).resolve().parents[2]


def _sources():
    """Every file whose content can end up compiled. TRON_NUMBA_SOURCES (folders, os.pathsep) is for tests."""
    given = os.environ.get("TRON_NUMBA_SOURCES")
    folders = [Path(p) for p in given.split(os.pathsep)] if given else \
        [_root() / name for name in ("tron", "agents", "experiments")]
    return sorted(p for folder in folders for p in folder.rglob("*.py") if "__pycache__" not in p.parts)


def cache_dir():
    """The cache folder for the current sources, or None: caching off, or the folder not writable."""
    if os.environ.get("TRON_NUMBA_CACHE", "1") == "0":
        return None
    digest = hashlib.sha256()
    for path in _sources():
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    folder = Path(os.environ.get("TRON_NUMBA_CACHE_ROOT") or _root() / ".numba_cache") / digest.hexdigest()[:16]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".probe"
        probe.touch()
        probe.unlink()
    except OSError:
        return None
    return folder


# Once per process: a folder that Numba finds unwritable makes it fall back to __pycache__ and then
# to $HOME, outside the repository, which the tournament forbids. So caching is on, in our folder,
# or off for the whole process.
@functools.cache
def cache_folder():
    """`cache_dir()`, chosen on the first compiled function, before anything compiles."""
    folder = cache_dir()
    if folder is not None:
        numba.config.CACHE_DIR = str(folder)
    return folder


def njit(*args, **kwargs):
    kwargs.setdefault("cache", cache_folder() is not None)
    return _njit(*args, **kwargs)


__all__ = ["njit", "prange", "cache_dir", "cache_folder"]
