"""The compiled-code cache follows every source file, and never writes outside its folder.

Numba's own cache checks only the file a function is defined in: a caller in another file kept the
old compiled body of a callee that had changed. And when its folder is not writable, Numba falls
back to __pycache__ and then to the home directory, which the tournament forbids (spec section 5).
Each test runs a fresh interpreter on a small package in a temporary folder, without .pyc files:
Python reuses one when the source keeps its size and its whole-second mtime, as an edit here does.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numba  # noqa: F401
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

CALLER = textwrap.dedent("""
    from tron.optimized._jit import njit
    from pkg.callee import f

    @njit
    def g():
        return f()
""")


def callee(value):
    return textwrap.dedent(f"""
        from tron.optimized._jit import njit

        @njit
        def f():
            return {value}
    """)


@unittest.skipUnless(HAVE_NUMBA, "Numba is not installed")
class TestJitCache(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pkg = self.tmp / "pkg"
        self.pkg.mkdir()
        (self.pkg / "__init__.py").write_text("")
        (self.pkg / "caller.py").write_text(CALLER)
        (self.pkg / "callee.py").write_text(callee(1))
        self.cache = self.tmp / "cache"
        self.home = self.tmp / "home"
        self.home.mkdir()

    def tearDown(self):
        for p in (self.cache, self.pkg):
            if p.exists():
                p.chmod(0o700)

    def run_g(self):
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.home), "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": os.pathsep.join((str(ROOT), str(self.tmp))),
               "TRON_NUMBA_SOURCES": str(self.pkg), "TRON_NUMBA_CACHE_ROOT": str(self.cache)}
        code = "import tron.optimized._jit as j; from pkg.caller import g; print(g(), j.cache_folder() is not None)"
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                             cwd=self.tmp)
        self.assertEqual(out.returncode, 0, out.stderr)
        value, cached = out.stdout.split()
        return int(value), cached == "True"

    def cache_files(self, where):
        return sorted(p for p in where.rglob("*.nb[ic]")) if where.exists() else []

    def test_a_callee_edit_reaches_its_caller(self):
        self.assertEqual(self.run_g(), (1, True))
        self.assertGreaterEqual(len(self.cache_files(self.cache)), 2)   # the cache was really used
        (self.pkg / "callee.py").write_text(callee(2))                  # caller.py is untouched
        self.assertEqual(self.run_g(), (2, True))

    def test_an_unwritable_cache_compiles_in_memory_and_writes_nowhere(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root ignores folder permissions")
        self.cache.mkdir()
        self.cache.chmod(0o500)
        self.assertEqual(self.run_g(), (1, False))
        self.assertEqual(self.cache_files(self.tmp), [])                # not __pycache__, not $HOME


if __name__ == "__main__":
    unittest.main()
