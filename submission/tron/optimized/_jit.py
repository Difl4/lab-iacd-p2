"""The only place Numba is imported.

Compiled functions are cached on disk in `.numba_cache/<hash>-numba<version>/` at the root of this copy of the code
(the repository, or submission/ for the released agent: tron.release), where the hash covers the content of every
source file under that root's tron/, agents/ and experiments/: an edit anywhere starts a new cache, so no caller keeps the old compiled body of a function it calls. When that folder
cannot be written, everything compiles in memory and nothing is written at all. Set
TRON_NUMBA_CACHE=0 to compile in memory anyway.

The cache is portable: it names files by their path inside the repository, never where the repository
lives, and on x86-64 it compiles for one fixed instruction set (x86-64-v3) rather than the host's. So a
cache built here loads on the tournament's machine, and `shipped_cache/<hash>/` (in submission/, built by
`python -m tron.release`, one folder per Numba version) seeds `.numba_cache/<hash>/` there: the
first import loads instead of compiling. A shipped folder that cannot be copied is read in place, and what it lacks
compiles in memory.
"""

import functools
import hashlib
import os
import platform
import shutil
from pathlib import Path

# Before Numba reads its configuration: the code and the cache key name one instruction set, not the host CPU.
_PORTABLE_CPU, _PORTABLE_NEEDS = "x86-64-v3", ("avx2", "fma", "bmi", "bmi2", "lzcnt", "movbe", "f16c")


def _portable_cpu():
    """x86-64-v3 when this machine runs it (the tournament's i7-9700 does) and nothing has set a target already."""
    if "NUMBA_CPU_NAME" in os.environ or platform.machine().lower() not in ("x86_64", "amd64"):
        return
    import llvmlite.binding as ll
    features = ll.get_host_cpu_features()
    if all(features.get(f) for f in _PORTABLE_NEEDS):
        os.environ["NUMBA_CPU_NAME"], os.environ["NUMBA_CPU_FEATURES"] = _PORTABLE_CPU, ""


_portable_cpu()

import numba  # noqa: E402
from numba import njit as _njit  # noqa: E402
from numba import objmode, prange, types  # noqa: E402
from numba.core import caching, cgutils  # noqa: E402
from numba.extending import intrinsic  # noqa: E402


def _root():
    return Path(__file__).resolve().parents[2]


def _folders():
    """The folders whose files can end up compiled. TRON_NUMBA_SOURCES (folders, os.pathsep) is for tests."""
    given = os.environ.get("TRON_NUMBA_SOURCES")
    return [Path(p).resolve() for p in given.split(os.pathsep)] if given else \
        [_root() / name for name in ("tron", "agents", "experiments")]


def _sources():
    """Every file whose content can end up compiled, with its name relative to its folder's parent."""
    return sorted((p.relative_to(folder.parent).as_posix(), p) for folder in _folders()
                  for p in folder.rglob("*.py") if "__pycache__" not in p.parts)


def _relative(py_file):
    """A source file's directory relative to its folder's parent, or None outside every folder."""
    path = Path(py_file).resolve()
    for folder in _folders():
        if path.is_relative_to(folder):
            return path.parent.relative_to(folder.parent).as_posix()
    return None


def _shipped_root():
    return Path(os.environ.get("TRON_NUMBA_SHIPPED_ROOT") or _root() / "shipped_cache")


def cache_name():
    """The cache of the current sources for this Numba (which reads no other version's cache): <hash>-numba<version>."""
    digest = hashlib.sha256()
    for name, path in _sources():
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return f"{digest.hexdigest()[:16]}-numba{numba.__version__}"


def _writable(folder):
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".probe"
        probe.touch()
        probe.unlink()
        return True
    except OSError:
        return False


def _seed(folder, shipped):
    """Copy the shipped cache into a cache folder not made yet; a failed copy leaves no folder behind."""
    if folder.exists() or not shipped.is_dir():
        return
    part = folder.with_name(folder.name + ".part")
    try:
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(shipped, part)
        part.rename(folder)
    except OSError:
        shutil.rmtree(part, ignore_errors=True)


def cache_dir():
    """(folder, writable) for the current sources, or None: caching off, or nothing to read or write."""
    if os.environ.get("TRON_NUMBA_CACHE", "1") == "0":
        return None
    name = cache_name()
    folder = Path(os.environ.get("TRON_NUMBA_CACHE_ROOT") or _root() / ".numba_cache") / name
    shipped = _shipped_root() / name
    _seed(folder, shipped)
    if _writable(folder):
        return folder, True
    return (shipped, False) if shipped.is_dir() else None


class _RepoLocator(caching._SourceFileBackedLocatorMixin, caching._CacheLocator):
    """Numba's locator for this copy's cache folder (cache_folder(), not Numba's one config.CACHE_DIR: a process that
    imports both tron and the released submission.tron keeps each copy's code apart), with the subfolder named by the
    file's place in the repository (Numba hashes the absolute path, which another machine does not share) and the
    file stamped by its content; a folder it cannot write is read."""

    def __init__(self, py_func, py_file):
        self._py_file = py_file
        self._lineno = py_func.__code__.co_firstlineno
        self._cache_path = os.path.join(str(cache_folder()), _relative(py_file).replace("/", "_"))

    def get_cache_path(self):
        return self._cache_path

    def get_source_stamp(self):
        """The file's content: Numba before 0.68 stamps its mtime, which every fresh copy of the repository changes."""
        return hashlib.sha256(Path(self._py_file).read_bytes()).hexdigest()

    @classmethod
    def from_function(cls, py_func, py_file):
        if cache_folder() is None or not os.path.exists(py_file) or _relative(py_file) is None:
            return None
        self = cls(py_func, py_file)
        try:
            self.ensure_cache_path()
        except OSError:
            if not os.path.isdir(self._cache_path):
                return None
        return self


def _save_nothing(self, sig, data):
    """Cache.save_overload when the cache is read only: what it lacks stays compiled in memory."""


# Once per process: a folder that Numba finds unwritable makes it fall back to __pycache__ and then
# to $HOME, outside the repository, which the tournament forbids. So caching is on, in our folder,
# read only from the shipped one, or off for the whole process.
@functools.cache
def cache_folder():
    """The cache folder of `cache_dir()`, chosen on the first compiled function, before anything compiles."""
    chosen = cache_dir()
    if chosen is None:
        return None
    folder, writable = chosen
    numba.config.CACHE_DIR = str(folder)
    if _RepoLocator not in caching.CacheImpl._locator_classes:
        caching.CacheImpl._locator_classes.insert(0, _RepoLocator)
    if not writable:
        caching.Cache.save_overload = _save_nothing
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


__all__ = ["njit", "objmode", "prange", "cache_dir", "cache_folder", "cache_name", "atomic_add", "atomic_cas"]
