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
from numba import objmode, prange, types
from numba.core import cgutils
from numba.extending import intrinsic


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


def _element(context, builder, aryty, ary, index):
    return cgutils.get_item_pointer(context, builder, aryty, context.make_array(aryty)(context, builder, ary), [index])


# Atomics for compiled code that several workers of a parallel loop share (agents/mcts shared tree, 21 Nov): LLVM's
# own instructions, which Numba does not name; sequentially consistent. 1-D arrays, an integer index.
@intrinsic
def atomic_add(typingctx, arr, index, value):
    """arr[index] += value, atomically (integer or float array); the value before."""
    def codegen(context, builder, sig, args):
        aryty = sig.args[0]
        ptr = _element(context, builder, aryty, args[0], args[1])
        v = context.cast(builder, args[2], sig.args[2], aryty.dtype)
        op = "fadd" if isinstance(aryty.dtype, types.Float) else "add"
        return builder.atomic_rmw(op, ptr, v, "seq_cst")
    return arr.dtype(arr, index, value), codegen


@intrinsic
def atomic_cas(typingctx, arr, index, expected, new):
    """arr[index] = new if it holds expected, atomically (integer array); the value before (expected: swapped)."""
    def codegen(context, builder, sig, args):
        aryty = sig.args[0]
        ptr = _element(context, builder, aryty, args[0], args[1])
        e = context.cast(builder, args[2], sig.args[2], aryty.dtype)
        n = context.cast(builder, args[3], sig.args[3], aryty.dtype)
        return builder.extract_value(builder.cmpxchg(ptr, e, n, "seq_cst", "seq_cst"), 0)
    return arr.dtype(arr, index, expected, new), codegen


__all__ = ["njit", "objmode", "prange", "cache_dir", "cache_folder", "atomic_add", "atomic_cas"]
